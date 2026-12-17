//! DECIMER.ai's job API. Never follow redirects, return a job token or
//! dereference URLs from a job. The browser sees pixels and plain text only.
use crate::{Result, progress};
use base64::{Engine, engine::general_purpose::STANDARD};
use reqwest::{Client, RequestBuilder, StatusCode, multipart, redirect};
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use std::time::Duration;
use tokio::{
    sync::{OwnedSemaphorePermit, Semaphore, oneshot},
    task::JoinSet,
    time,
};

const MIB: usize = 1024 * 1024;
const MAX_CROP_BYTES: usize = 3 * MIB;
const MAX_TOTAL_CROP_BYTES: usize = 12 * MIB;
const MAX_TOTAL_CROP_PIXELS: u64 = 24_000_000;
const CROP_CONCURRENCY: usize = 8;
const INVALID: &str = "Invalid DECIMER response.";
const CLEANUP: &str = "Could not confirm remote deletion. The service's retention policy applies.";

#[derive(Deserialize)]
struct Created {
    id: String,
}

#[derive(Deserialize)]
struct Stage {
    name: String,
    state: String,
}

#[derive(Deserialize)]
struct Warning {
    message: String,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Job {
    id: String,
    status: String,
    pages: usize,
    pages_processed: usize,
    #[serde(default)]
    stages: Vec<Stage>,
    #[serde(default)]
    results: Vec<Structure>,
    #[serde(default)]
    warnings: Vec<Warning>,
    #[serde(default)]
    truncated: bool,
    #[serde(default)]
    structures_dropped: usize,
}

// Dropping unknown fields here also discards large SVG and molfile payloads.
#[derive(Deserialize, Serialize)]
#[serde(rename_all(deserialize = "camelCase"))]
struct Structure {
    index: usize,
    #[serde(rename(deserialize = "pageIndex"))]
    page: usize,
    smiles: String,
    confidence: f64,
    valid: bool,
    #[serde(default)]
    incomplete: bool,
    is_structure: Option<bool>,
    #[serde(skip_deserializing)]
    crop: Option<String>,
}

#[derive(Serialize)]
pub struct Review {
    #[serde(rename = "type")]
    kind: &'static str,
    pages: usize,
    pages_processed: usize,
    structures_dropped: usize,
    truncated: bool,
    warnings: Vec<String>,
    results: Vec<Structure>,
}

fn network(err: reqwest::Error) -> String {
    // Do not leak the capability URL, upload details or transport internals.
    if err.is_timeout() {
        "DECIMER request timed out.".into()
    } else {
        "Could not reach DECIMER. Check the service address and network.".into()
    }
}

async fn fetch(request: RequestBuilder, limit: usize) -> Result<Vec<u8>> {
    let mut response = request.send().await.map_err(network)?;
    let status = response.status();
    if !status.is_success() {
        let reason = match status.as_u16() {
            400 | 422 => "Cannot read this file. Check for damage or PDF encryption.",
            404 => "Job expired or endpoint unavailable.",
            413 => "File size, pixel count or processing limit exceeded.",
            415 => "Unsupported file type.",
            429 | 503 => "Service busy. Please try again later.",
            300..=399 => "Redirect refused. Configure the final service origin.",
            _ => "Request failed.",
        };
        return Err(format!("DECIMER HTTP {}. {reason}", status.as_u16()));
    }
    let mut data = Vec::new();
    while let Some(chunk) = response.chunk().await.map_err(network)? {
        if chunk.len() > limit - data.len() {
            return Err("DECIMER response exceeds the size limit.".into());
        }
        data.extend_from_slice(&chunk);
    }
    Ok(data)
}

fn valid_id(id: &str) -> bool {
    id.len() == 32
        && id
            .bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
}

pub async fn run(
    endpoint: &str,
    bytes: Vec<u8>,
    (ext, mime): (&str, &str),
    mut cancel: oneshot::Receiver<()>,
) -> Result<Review> {
    let client = Client::builder()
        .user_agent("ZAO-Workbench/DECIMER")
        .no_proxy()
        .redirect(redirect::Policy::none())
        .connect_timeout(Duration::from_secs(10))
        .timeout(Duration::from_secs(30))
        .build()
        .map_err(network)?;
    let part = multipart::Part::bytes(bytes)
        .file_name(format!("structure.{ext}"))
        .mime_str(mime)
        .map_err(network)?;
    let jobs = format!("{endpoint}/api/jobs");
    let request = client
        .post(&jobs)
        .multipart(multipart::Form::new().part("file", part))
        .timeout(Duration::from_secs(120));
    progress("upload", 0)?;
    let response = tokio::select! {
        biased;
        _ = &mut cancel => return Err("Cancelled.".into()),
        result = fetch(request, 8 * MIB) => result?,
    };
    let Created { id } = serde_json::from_slice(&response).map_err(|_| INVALID)?;
    if !valid_id(&id) {
        return Err(INVALID.into());
    }
    let url = format!("{jobs}/{id}");
    let mut result = tokio::select! {
        _ = cancel => Err("Cancelled.".into()),
        _ = time::sleep(Duration::from_secs(12 * 60)) => Err("DECIMER job timed out.".into()),
        result = poll(&client, &url, &id) => result,
    };

    // A known job must be released on all exits, including parse errors,
    // disconnects, and successful downloads. Missing means already deleted.
    let deleted = client
        .delete(&url)
        .timeout(Duration::from_secs(4))
        .send()
        .await;
    if !matches!(deleted, Ok(r) if matches!(r.status(), StatusCode::NO_CONTENT | StatusCode::NOT_FOUND))
    {
        match &mut result {
            Ok(review) => review.warnings.push(CLEANUP.into()),
            Err(message) => message.push_str(&format!(" {CLEANUP}")),
        }
    }
    result
}

async fn poll(client: &Client, url: &str, id: &str) -> Result<Review> {
    loop {
        let bytes = fetch(client.get(url).header("Cache-Control", "no-store"), 8 * MIB).await?;
        let job: Job = serde_json::from_slice(&bytes).map_err(|_| INVALID)?;
        if job.id != id {
            return Err(INVALID.into());
        }
        let stage = match job.status.as_str() {
            "queued" => "queued",
            "running" => job
                .stages
                .iter()
                .rev()
                .find(|stage| stage.state == "active")
                .map(|stage| stage.name.as_str())
                .filter(|s| matches!(*s, "render" | "segment" | "recognise" | "check"))
                .unwrap_or("running"),
            "done" => return review(client, url, job).await,
            "failed" => return Err("DECIMER could not process this document.".into()),
            _ => return Err(INVALID.into()),
        };
        progress(stage, job.results.len())?;
        time::sleep(Duration::from_millis(1500)).await;
    }
}

async fn review(client: &Client, url: &str, mut job: Job) -> Result<Review> {
    if job.results.len() > 20 || job.pages_processed > job.pages {
        return Err("Unexpected DECIMER limits. Use up to 20 structures per job.".into());
    }
    job.results.sort_unstable_by_key(|item| item.index);
    for (n, item) in job.results.iter_mut().enumerate() {
        if item.index != n
            || item.page >= job.pages_processed
            || item.smiles.len() > 2048
            || !(0.0..=1.0).contains(&item.confidence)
        {
            return Err(INVALID.into());
        }
        item.page += 1;
    }

    let total = job.results.len();
    if total > 0 {
        progress("crops", 0)?;
        // A mostly white drawing compresses extremely well. Limit decoded
        // dimensions too, across all the previews shown in a single dialog.
        let mut bytes_left = MAX_TOTAL_CROP_BYTES;
        let mut pixels_left = MAX_TOTAL_CROP_PIXELS;
        let sem = Arc::new(Semaphore::new(CROP_CONCURRENCY));
        let mut tasks: JoinSet<(usize, Option<(Vec<u8>, u64)>, OwnedSemaphorePermit)> =
            JoinSet::new();
        let mut pending: Vec<Option<(Option<(Vec<u8>, u64)>, OwnedSemaphorePermit)>> =
            (0..total).map(|_| None).collect();
        let mut next_to_spawn = 0;
        let mut next_to_commit = 0;
        let mut completed = 0;

        let spawn_ready = |tasks: &mut JoinSet<_>,
                           next_to_spawn: &mut usize,
                           bytes_left: usize,
                           sem: &Arc<Semaphore>| {
            while *next_to_spawn < total {
                let Ok(permit) = sem.clone().try_acquire_owned() else {
                    break;
                };
                let n = *next_to_spawn;
                *next_to_spawn += 1;
                let client = client.clone();
                let crop_url = format!("{url}/media/crop-{n}.png");
                let limit = bytes_left.min(MAX_CROP_BYTES);
                tasks.spawn(async move {
                    let request = client.get(crop_url).timeout(Duration::from_secs(10));
                    let outcome = fetch(request, limit)
                        .await
                        .ok()
                        .and_then(|png| preview_pixels(&png).map(|pixels| (png, pixels)));
                    (n, outcome, permit)
                });
            }
        };

        spawn_ready(&mut tasks, &mut next_to_spawn, bytes_left, &sem);

        'crops: while let Some(joined) = tasks.join_next().await {
            let Ok((n, outcome, permit)) = joined else {
                continue;
            };
            completed += 1;
            progress("crops", completed)?;
            pending[n] = Some((outcome, permit));

            while next_to_commit < total {
                let Some((outcome, _permit)) = pending[next_to_commit].take() else {
                    break;
                };
                if bytes_left > 0
                    && pixels_left > 0
                    && let Some((png, pixels)) = outcome
                    && png.len() <= bytes_left
                    && pixels <= pixels_left
                {
                    bytes_left -= png.len();
                    pixels_left -= pixels;
                    job.results[next_to_commit].crop =
                        Some(format!("data:image/png;base64,{}", STANDARD.encode(png)));
                }
                next_to_commit += 1;
                if bytes_left == 0 || pixels_left == 0 {
                    tasks.abort_all();
                    pending.clear();
                    break 'crops;
                }
            }

            spawn_ready(&mut tasks, &mut next_to_spawn, bytes_left, &sem);
        }
    }

    Ok(Review {
        kind: "done",
        pages: job.pages,
        pages_processed: job.pages_processed,
        structures_dropped: job.structures_dropped,
        truncated: job.truncated,
        warnings: job
            .warnings
            .into_iter()
            .take(32)
            .map(|w| w.message.chars().take(500).collect())
            .collect(),
        results: job.results,
    })
}

fn preview_pixels(bytes: &[u8]) -> Option<u64> {
    if !bytes.starts_with(b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR") || bytes.len() < 24 {
        return None;
    }
    let width = u32::from_be_bytes(bytes[16..20].try_into().unwrap());
    let height = u32::from_be_bytes(bytes[20..24].try_into().unwrap());
    let pixels = u64::from(width) * u64::from(height);
    (1..=12_000_000).contains(&pixels).then_some(pixels)
}

#[cfg(test)]
mod tests;
