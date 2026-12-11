mod acoustic_batch;
mod audio;
mod evaluation;
mod judge;
mod profile;
mod relevance;
mod speech;
mod turns;

use std::{
    env, fs,
    net::SocketAddr,
    path::{Path, PathBuf},
    sync::Arc,
    thread,
    time::Duration,
};

use anyhow::{Context, Result};
use axum::{
    Json, Router,
    extract::{DefaultBodyLimit, Multipart, Path as RoutePath, Query, State},
    http::{StatusCode, header},
    response::{Html, IntoResponse, Response},
    routing::{get, post},
};
use fs2::FileExt;
use rusqlite::{Connection, OptionalExtension, params};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::{io::AsyncWriteExt, sync::Semaphore};

use crate::{
    audio::{MAX_UPLOAD, TooLong},
    evaluation::Options,
    judge::{Judge, JudgeOptions},
    profile::{ChannelMode, Profiles},
};

struct Jobs {
    directory: PathBuf,
    _lock: fs::File,
}

impl Jobs {
    fn open(directory: PathBuf) -> Result<Self> {
        fs::create_dir_all(&directory)?;
        let lock = fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(directory.join(".worker.lock"))?;
        FileExt::try_lock_exclusive(&lock).context("The Sonda data directory is already in use")?;
        let jobs = Self {
            directory: directory.canonicalize()?,
            _lock: lock,
        };
        jobs.connect()?.execute_batch(
            "
            PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS jobs (
                id TEXT PRIMARY KEY, state TEXT NOT NULL, options TEXT NOT NULL, output TEXT
            );
            UPDATE jobs SET state='queued' WHERE state='running';
        ",
        )?;
        Ok(jobs)
    }

    fn connect(&self) -> Result<Connection> {
        let db = Connection::open(self.directory.join("jobs.sqlite3"))?;
        db.busy_timeout(Duration::from_secs(5))?;
        Ok(db)
    }

    fn path(&self, id: &str) -> PathBuf {
        self.directory.join(format!("{id}.upload"))
    }

    fn enqueue(&self, id: &str, options: Options) -> Result<()> {
        self.connect()?.execute(
            "INSERT INTO jobs VALUES (?,'queued',?,NULL)",
            params![id, serde_json::to_string(&options)?],
        )?;
        Ok(())
    }

    fn get(&self, id: &str) -> Result<Option<Value>> {
        let db = self.connect()?;
        let result = db
            .query_row("SELECT state,output FROM jobs WHERE id=?", [id], |row| {
                Ok((row.get::<_, String>(0)?, row.get::<_, Option<String>>(1)?))
            })
            .optional()?;
        let Some((state, output)) = result else {
            return Ok(None);
        };
        let mut value = json!({"id":id,"status":state});
        if let Some(output) = output {
            let output: Value = serde_json::from_str(&output)?;
            if let Some(entries) = output.as_object() {
                value.as_object_mut().unwrap().extend(entries.clone());
            }
        }
        Ok(Some(value))
    }

    fn next(&self) -> Result<Option<(String, String)>> {
        Ok(self
            .connect()?
            .query_row(
                "UPDATE jobs SET state='running'
             WHERE rowid=(SELECT rowid FROM jobs WHERE state='queued' ORDER BY rowid LIMIT 1)
             RETURNING id,options",
                [],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .optional()?)
    }

    fn finish(&self, id: &str, state: &str, value: &Value) -> Result<()> {
        self.connect()?.execute(
            "UPDATE jobs SET state=?,output=? WHERE id=?",
            params![state, serde_json::to_string(value)?, id],
        )?;
        let _ = fs::remove_file(self.path(id));
        Ok(())
    }

    fn run(&self, judge: Judge, profiles: Arc<Profiles>) {
        loop {
            match self.next() {
                Ok(Some((id, options))) => {
                    let path = self.path(&id);
                    let (state, output) =
                        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            evaluate_job(&path, &options, &judge, &profiles)
                        }))
                        .unwrap_or_else(|_| {
                            eprintln!("Evaluation {id} panicked");
                            failed()
                        });
                    loop {
                        match self.finish(&id, state, &output) {
                            Ok(()) => break,
                            Err(error) => {
                                eprintln!("Unable to store evaluation {id}: {error:#}");
                                thread::sleep(Duration::from_secs(1));
                            }
                        }
                    }
                }
                Ok(None) => thread::sleep(Duration::from_millis(250)),
                Err(error) => {
                    eprintln!("Job queue: {error:#}");
                    thread::sleep(Duration::from_secs(1));
                }
            }
        }
    }
}

fn failed() -> (&'static str, Value) {
    (
        "failed",
        json!({"error":{"code":"evaluation_error","message":"Evaluation failed."}}),
    )
}

fn evaluate_job(
    path: &Path,
    options: &str,
    judge: &Judge,
    profiles: &Profiles,
) -> (&'static str, Value) {
    let Ok(options) = serde_json::from_str::<Options>(options) else {
        return failed();
    };
    let Some(profile) = profiles.get(options.selected_profile()) else {
        return (
            "failed",
            json!({"error":{"code":"profile_unavailable","message":"The queued profile is unavailable."}}),
        );
    };
    let audio = match audio::decode(path) {
        Ok(audio) => audio,
        Err(error) => {
            let code = if error.is::<TooLong>() {
                "duration_exceeded"
            } else {
                "invalid_audio"
            };
            return (
                "rejected",
                json!({"error":{"code":code,"message":error.to_string()}}),
            );
        }
    };
    match evaluation::evaluate(audio, path, options, profile, judge) {
        Ok(mut report) => {
            judge.redact(&mut report);
            ("completed", json!({"report":report}))
        }
        Err(error) => {
            eprintln!("Evaluation {}: {error:#}", path.display());
            failed()
        }
    }
}

#[derive(Clone)]
struct AppState {
    jobs: Arc<Jobs>,
    profiles: Arc<Profiles>,
    acoustic_batch_slot: Arc<Semaphore>,
}

#[derive(Deserialize)]
struct UploadQuery {
    profile: Option<String>,
}

struct ApiError(StatusCode, String);
impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (self.0, Json(json!({"detail":self.1}))).into_response()
    }
}

impl ApiError {
    fn bad(message: impl Into<String>) -> Self {
        Self(StatusCode::UNPROCESSABLE_ENTITY, message.into())
    }
    fn internal(error: impl std::fmt::Display) -> Self {
        eprintln!("API: {error}");
        Self(
            StatusCode::INTERNAL_SERVER_ERROR,
            "Sonda could not complete the request.".into(),
        )
    }
}

async fn receive_audio(
    mut field: axum::extract::multipart::Field<'_>,
    directory: &Path,
) -> Result<tempfile::NamedTempFile, ApiError> {
    if field.file_name().is_none() {
        return Err(ApiError::bad("The file field must be a file upload."));
    }
    let named = tempfile::NamedTempFile::new_in(directory).map_err(ApiError::internal)?;
    let mut output = tokio::fs::File::from_std(named.reopen().map_err(ApiError::internal)?);
    let mut size = 0;
    while let Some(chunk) = field
        .chunk()
        .await
        .map_err(|error| ApiError(error.status(), error.body_text()))?
    {
        size += chunk.len();
        if size > MAX_UPLOAD {
            return Err(ApiError(
                StatusCode::PAYLOAD_TOO_LARGE,
                "The upload exceeds 256 MiB.".into(),
            ));
        }
        output.write_all(&chunk).await.map_err(ApiError::internal)?;
    }
    if size == 0 {
        return Err(ApiError::bad("The upload is empty."));
    }
    output.sync_all().await.map_err(ApiError::internal)?;
    Ok(named)
}

async fn score_utmos_batch(
    State(AppState {
        jobs,
        acoustic_batch_slot,
        ..
    }): State<AppState>,
    mut input: Multipart,
) -> Result<Json<acoustic_batch::BatchReport>, ApiError> {
    let mut audio = None;
    let mut manifest = None;
    while let Some(mut field) = input
        .next_field()
        .await
        .map_err(|error| ApiError(error.status(), error.body_text()))?
    {
        match field.name() {
            Some("file") if audio.is_none() => {
                audio = Some(receive_audio(field, &jobs.directory).await?);
            }
            Some("manifest") if manifest.is_none() => {
                let mut bytes = Vec::new();
                while let Some(chunk) = field
                    .chunk()
                    .await
                    .map_err(|error| ApiError(error.status(), error.body_text()))?
                {
                    if bytes.len() + chunk.len() > acoustic_batch::MAX_MANIFEST_BYTES {
                        return Err(ApiError(
                            StatusCode::PAYLOAD_TOO_LARGE,
                            "The manifest exceeds 256 KiB.".into(),
                        ));
                    }
                    bytes.extend(chunk);
                }
                manifest = Some(
                    serde_json::from_slice::<acoustic_batch::Manifest>(&bytes)
                        .map_err(|error| ApiError::bad(format!("Invalid manifest: {error}")))?,
                );
            }
            _ => return Err(ApiError::bad("Send exactly one file and one manifest.")),
        }
    }
    let audio = audio.ok_or_else(|| ApiError::bad("The file field is required."))?;
    let manifest = manifest.ok_or_else(|| ApiError::bad("The manifest field is required."))?;
    let slot = acoustic_batch_slot.try_acquire_owned().map_err(|_| {
        ApiError(
            StatusCode::SERVICE_UNAVAILABLE,
            "A UTMOS batch is already running. Retry the batch.".into(),
        )
    })?;
    let report = tokio::task::spawn_blocking(move || {
        // Keep the upload and slot alive until inference finishes, including on disconnect.
        let _slot = slot;
        let decoded =
            audio::decode(audio.path()).map_err(|error| ApiError::bad(error.to_string()))?;
        let channel = manifest.agent_channel;
        let windows = manifest
            .into_windows(&decoded)
            .map_err(|error| ApiError::bad(error.to_string()))?;
        acoustic_batch::score(decoded, channel, windows).map_err(ApiError::internal)
    })
    .await
    .map_err(ApiError::internal)??;
    Ok(Json(report))
}

async fn upload(
    State(AppState { jobs, profiles, .. }): State<AppState>,
    Query(query): Query<UploadQuery>,
    mut input: Multipart,
) -> Result<impl IntoResponse, ApiError> {
    let id = uuid::Uuid::new_v4().simple().to_string();
    let mut options = Options {
        profile_id: query.profile,
        ..Options::default()
    };
    if profiles.get(options.selected_profile()).is_none() {
        return Err(ApiError::bad(
            "Unknown evaluation profile. See GET /v1/profiles.",
        ));
    }
    let mut audio = None;
    while let Some(mut field) = input
        .next_field()
        .await
        .map_err(|error| ApiError(error.status(), error.body_text()))?
    {
        let name = field.name().unwrap_or_default().to_owned();
        if name == "file" {
            if audio.is_some() {
                return Err(ApiError::bad("Send one file per evaluation."));
            }
            audio = Some(receive_audio(field, &jobs.directory).await?);
        } else if matches!(
            name.as_str(),
            "profile" | "channel_mode" | "language" | "context"
        ) {
            let mut bytes = Vec::new();
            while let Some(chunk) = field
                .chunk()
                .await
                .map_err(|error| ApiError(error.status(), error.body_text()))?
            {
                if bytes.len() + chunk.len() > 6000 {
                    return Err(ApiError::bad("Form option is too long."));
                }
                bytes.extend(chunk);
            }
            let value = String::from_utf8(bytes)
                .map_err(|_| ApiError::bad("Form options must be UTF-8."))?;
            if value.is_empty() {
                continue;
            }
            match name.as_str() {
                "profile" if matches!(value.as_str(), "wideband" | "telephone") => {
                    options.bandwidth_preset = Some(value)
                }
                "channel_mode" if value == "separate" => {
                    options.channel_mode = Some(ChannelMode::Separate)
                }
                "channel_mode" if value == "mix" => options.channel_mode = Some(ChannelMode::Mix),
                "language"
                    if (2..=3).contains(&value.len())
                        && value.bytes().all(|b| b.is_ascii_lowercase()) =>
                {
                    options.language = Some(value)
                }
                "context" if value.chars().count() <= 1500 => options.context = value,
                _ => return Err(ApiError::bad(format!("Invalid {name}."))),
            }
        }
    }
    let stored = audio.ok_or_else(|| ApiError::bad("The file field is required."))?;
    let key = id.clone();
    let path = jobs.path(&key);
    tokio::task::spawn_blocking(move || -> Result<()> {
        stored.persist_noclobber(&path)?;
        if let Err(error) = jobs.enqueue(&key, options) {
            let _ = fs::remove_file(path);
            return Err(error);
        }
        Ok(())
    })
    .await
    .map_err(ApiError::internal)?
    .map_err(ApiError::internal)?;
    Ok((
        StatusCode::ACCEPTED,
        Json(json!({"id":id,"status":"queued","result_url":format!("/v1/evaluations/{id}")})),
    ))
}

async fn result(
    State(AppState { jobs, .. }): State<AppState>,
    RoutePath(id): RoutePath<String>,
) -> Result<Json<Value>, ApiError> {
    let value = tokio::task::spawn_blocking(move || jobs.get(&id))
        .await
        .map_err(ApiError::internal)?
        .map_err(ApiError::internal)?;
    value
        .map(Json)
        .ok_or_else(|| ApiError(StatusCode::NOT_FOUND, "Evaluation not found.".into()))
}

async fn docs() -> Html<&'static str> {
    Html(
        r##"<!doctype html><html lang="en"><meta charset="utf-8"><title>Sonda API</title>
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/swagger-ui-dist@5/swagger-ui.css">
<div id="swagger-ui"></div>
<script src="https://cdn.jsdelivr.net/npm/swagger-ui-dist@5/swagger-ui-bundle.js"></script>
<script>SwaggerUIBundle({url:"/openapi.json",dom_id:"#swagger-ui"})</script></html>"##,
    )
}

#[tokio::main]
async fn main() -> Result<()> {
    let args = env::args_os()
        .skip(1)
        .map(|arg| {
            arg.into_string()
                .map_err(|_| anyhow::anyhow!("Startup options must be UTF-8"))
        })
        .collect::<Result<Vec<_>>>()?;
    if args.len() == 1 && matches!(args[0].as_str(), "--help" | "-h") {
        println!("Usage: sonda [--judge-url URL] [--judge-api-key KEY] [--judge-model MODEL]");
        println!(
            "Environment: SONDA_JUDGE_URL, SONDA_JUDGE_API_KEY, SONDA_JUDGE_MODEL, SONDA_PROFILES_DIR"
        );
        return Ok(());
    }
    let judge_options = JudgeOptions::parse(args, |key| env::var(key).ok())?;
    let profiles_dir = env::var_os("SONDA_PROFILES_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| "profiles".into());
    let profiles = Arc::new(Profiles::load(&profiles_dir)?);
    let directory = env::var_os("SONDA_DATA")
        .map(PathBuf::from)
        .unwrap_or_else(|| ".sonda".into());
    let address: SocketAddr = env::var("SONDA_BIND")
        .unwrap_or_else(|_| "127.0.0.1:8765".into())
        .parse()?;
    let listener = tokio::net::TcpListener::bind(address).await?;
    let jobs = Arc::new(Jobs::open(directory)?);
    let worker = Arc::clone(&jobs);
    let worker_profiles = Arc::clone(&profiles);
    let (ready, started) = std::sync::mpsc::sync_channel(1);
    // The blocking HTTP judge and native inference run on the durable job worker.
    thread::Builder::new()
        .name("sonda-worker".into())
        .spawn(move || match Judge::new(judge_options) {
            Ok(judge) => {
                eprintln!(
                    "External judge {} (auth: {})",
                    if judge.configured() {
                        "configured"
                    } else {
                        "disabled"
                    },
                    judge.auth_status()
                );
                let _ = ready.send(Ok(()));
                worker.run(judge, worker_profiles);
            }
            Err(error) => {
                let _ = ready.send(Err(error));
            }
        })?;
    started.recv()??;
    let router = Router::new()
        .route(
            "/health",
            get(|| async { Json(json!({"status":"ok","service":"sonda"})) }),
        )
        .route(
            "/v1/profiles",
            get(|State(state): State<AppState>| async move {
                Json(json!({"profiles": state.profiles.list().collect::<Vec<_>>()}))
            }),
        )
        .route("/v1/acoustics/utmos/batch", post(score_utmos_batch))
        .route("/v1/evaluations", post(upload))
        .route("/v1/evaluations/{id}", get(result))
        .route("/docs", get(docs))
        .route(
            "/openapi.json",
            get(|| async {
                (
                    [(header::CONTENT_TYPE, "application/json")],
                    include_str!("openapi.json"),
                )
            }),
        )
        .layer(DefaultBodyLimit::max(MAX_UPLOAD + 1024 * 1024))
        .with_state(AppState {
            jobs,
            profiles,
            acoustic_batch_slot: Arc::new(Semaphore::new(1)),
        });
    eprintln!("Sonda listening on http://{address}");
    axum::serve(listener, router).await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn requeues_interrupted_work_and_retains_the_saved_report() -> Result<()> {
        let folder = tempfile::tempdir()?;
        let jobs = Jobs::open(folder.path().into())?;
        jobs.enqueue("test-job", Options::default())?;
        assert_eq!(jobs.next()?.unwrap().0, "test-job");
        assert_eq!(jobs.get("test-job")?.unwrap()["status"], "running");
        drop(jobs);

        let jobs = Jobs::open(folder.path().into())?;
        assert_eq!(jobs.get("test-job")?.unwrap()["status"], "queued");
        let report = json!({"report":{"estimated_pesq":3.9469974040985107}});
        jobs.finish("test-job", "completed", &report)?;
        assert_eq!(jobs.get("test-job")?.unwrap()["report"], report["report"]);
        Ok(())
    }
}
