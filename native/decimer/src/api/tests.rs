//! Real HTTP, restricted to a loopback listener. No live jobs or credentials.
use super::*;
use serde_json::json;
use std::collections::HashSet;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Instant;
use tiny_http::{Header, Method, Request, Response, Server};

const ID: &str = "0123456789abcdef0123456789abcdef";

fn png_with_dims(width: u32, height: u32) -> Vec<u8> {
    let mut png = b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR".to_vec();
    png.extend(width.to_be_bytes());
    png.extend(height.to_be_bytes());
    png
}

fn crop_index(path: &str, job_url: &str) -> Option<usize> {
    path.strip_prefix(&format!("{job_url}/media/crop-"))?
        .strip_suffix(".png")?
        .parse()
        .ok()
}

/// One-thread-per-connection HTTP/1.1 mock server for high-concurrency tests,
/// avoiding tiny_http 0.12's 4-thread TaskPool wakeup race under >4 simultaneous connections.
fn serve_concurrent(
    handler: impl Fn(&str, &str) -> (u16, Vec<u8>) + Send + Sync + 'static,
) -> (String, std::thread::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let origin = format!("http://{addr}");
    let handler = Arc::new(handler);
    let done = Arc::new(AtomicBool::new(false));
    let task = std::thread::spawn(move || {
        let mut workers = Vec::new();
        while !done.load(Ordering::Acquire) {
            let Ok((stream, _)) = listener.accept() else {
                break;
            };
            if done.load(Ordering::Acquire) {
                break;
            }
            let handler = Arc::clone(&handler);
            let done = Arc::clone(&done);
            workers.push(std::thread::spawn(move || {
                let mut reader = BufReader::new(stream);
                let mut request_line = String::new();
                if reader.read_line(&mut request_line).unwrap_or(0) == 0 {
                    return;
                }
                let mut parts = request_line.split_whitespace();
                let (Some(method), Some(path)) = (parts.next(), parts.next()) else {
                    return;
                };
                let mut content_length = 0usize;
                loop {
                    let mut line = String::new();
                    if reader.read_line(&mut line).unwrap_or(0) == 0
                        || line == "\r\n"
                        || line == "\n"
                    {
                        break;
                    }
                    if let Some((name, value)) = line.split_once(':')
                        && name.eq_ignore_ascii_case("content-length")
                    {
                        content_length = value.trim().parse().unwrap_or(0);
                    }
                }
                if content_length > 0 {
                    let mut sink = vec![0u8; content_length];
                    let _ = reader.read_exact(&mut sink);
                }
                let (status, body) = handler(method, path);
                let mut stream = reader.into_inner();
                let header = format!(
                    "HTTP/1.1 {status} OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                );
                let _ = stream.write_all(header.as_bytes());
                let _ = stream.write_all(&body);
                let _ = stream.flush();
                if method == "DELETE" {
                    done.store(true, Ordering::Release);
                    let _ = TcpStream::connect(addr);
                }
            }));
        }
        for worker in workers {
            worker.join().unwrap();
        }
    });
    (origin, task)
}

fn next(server: &Server, method: Method, path: &str) -> Request {
    let request = server
        .recv_timeout(Duration::from_secs(5))
        .unwrap()
        .expect("missing request");
    assert_eq!(request.method(), &method);
    assert_eq!(request.url(), path);
    request
}

fn serve(handler: impl FnOnce(Server) + Send + 'static) -> (String, std::thread::JoinHandle<()>) {
    let server = Server::http("127.0.0.1:0").unwrap();
    let origin = format!("http://{}", server.server_addr());
    (origin, std::thread::spawn(move || handler(server)))
}

fn create(server: &Server) -> String {
    let mut post = next(server, Method::Post, "/api/jobs");
    let mut body = String::new();
    post.as_reader().read_to_string(&mut body).unwrap();
    assert!(body.contains("name=\"file\"; filename=\"structure.pdf\""));
    assert!(body.contains("%PDF-1.7"));
    let response = json!({"id": ID}).to_string();
    post.respond(Response::from_string(response).with_status_code(202))
        .unwrap();
    format!("/api/jobs/{ID}")
}

async fn submit(endpoint: &str, cancel: oneshot::Receiver<()>) -> Result<Review> {
    run(
        endpoint,
        b"%PDF-1.7".to_vec(),
        ("pdf", "application/pdf"),
        cancel,
    )
    .await
}

#[tokio::test(flavor = "current_thread")]
async fn review_sorts_converts_pages_and_only_fetches_own_png_crops() {
    let (origin, task) = serve(|server| {
        let url = create(&server);
        let response = json!({
            "id":ID, "status":"done", "pages":12, "pagesProcessed":10,
            "truncated":true, "structuresDropped":1, "warnings":[{"message":"Page limit"}],
            "results":[
                {"index":1, "pageIndex":8, "smiles":"C", "valid":true, "incomplete":true,
                 "confidence":0.6, "isStructure":false, "cropUrl":"http://untrusted.invalid/"},
                {"index":0, "pageIndex":0, "smiles":"CCO", "valid":true, "confidence":0.9,
                 "svg":"ignored", "crop":"ignored"}
            ]
        });
        next(&server, Method::Get, &url)
            .respond(Response::from_string(response.to_string()))
            .unwrap();
        let png = png_with_dims(1, 1);
        let mut seen = HashSet::new();
        loop {
            let req = server
                .recv_timeout(Duration::from_secs(5))
                .unwrap()
                .expect("missing request");
            if req.method() == &Method::Delete && req.url() == url {
                req.respond(Response::empty(204)).unwrap();
                break;
            }
            assert_eq!(req.method(), &Method::Get);
            let idx = crop_index(req.url(), &url).expect("unexpected request path");
            assert!(seen.insert(idx), "duplicate crop request {idx}");
            match idx {
                0 => req.respond(Response::from_data(png.clone())).unwrap(),
                1 => req.respond(Response::from_string("<svg/>")).unwrap(),
                other => panic!("unexpected crop index {other}"),
            }
        }
        assert_eq!(seen, HashSet::from([0, 1]));
    });
    let (_tx, rx) = oneshot::channel();
    let review = submit(&origin, rx).await.unwrap();
    task.join().unwrap();
    let value = serde_json::to_value(review).unwrap();
    assert_eq!(value["type"], "done");
    assert_eq!(value["warnings"], json!(["Page limit"]));
    assert_eq!(value["structures_dropped"], 1);
    let rows = &value["results"];
    assert_eq!(rows[0]["page"], 1);
    assert_eq!(rows[0]["smiles"], "CCO");
    assert!(
        rows[0]["crop"]
            .as_str()
            .unwrap()
            .starts_with("data:image/png;base64,")
    );
    assert_eq!(rows[1]["page"], 9);
    assert_eq!(rows[1]["is_structure"], false);
    assert_eq!(rows[1]["incomplete"], true);
    assert!(rows[1]["crop"].is_null());
    assert!(!value.to_string().contains(ID));
    assert!(!value.to_string().contains("ignored"));
}

#[tokio::test(flavor = "current_thread")]
async fn disconnect_during_poll_deletes_the_job() {
    let (tx, rx) = oneshot::channel();
    let (origin, task) = serve(|server| {
        let url = create(&server);
        let get = next(&server, Method::Get, &url);
        tx.send(()).unwrap();
        next(&server, Method::Delete, &url)
            .respond(Response::empty(204))
            .unwrap();
        drop(get);
    });
    assert_eq!(submit(&origin, rx).await.err().unwrap(), "Cancelled.");
    task.join().unwrap();
}

#[tokio::test(flavor = "current_thread")]
async fn failed_or_mismatched_jobs_are_cleaned_up() {
    for (id, state) in [(ID, "failed"), ("another", "done")] {
        let (origin, task) = serve(move |server| {
            let url = create(&server);
            let job = json!({"id":id, "status":state, "pages":1, "pagesProcessed":1});
            next(&server, Method::Get, &url)
                .respond(Response::from_string(job.to_string()))
                .unwrap();
            next(&server, Method::Delete, &url)
                .respond(Response::empty(500))
                .unwrap();
        });
        let (_tx, rx) = oneshot::channel();
        let error = submit(&origin, rx).await.err().unwrap();
        task.join().unwrap();
        assert!(error.contains(CLEANUP));
        assert!(!error.contains(ID));
    }
}

#[tokio::test(flavor = "current_thread")]
async fn reject_redirects_rate_limits_and_malformed_identifiers() {
    for (code, expected) in [(307, "Redirect"), (429, "busy"), (202, INVALID)] {
        let (origin, task) = serve(move |server| {
            let reply = Response::from_string(r#"{"id":"../../private"}"#)
                .with_status_code(code)
                .with_header(Header::from_bytes("Location", "/private").unwrap());
            next(&server, Method::Post, "/api/jobs")
                .respond(reply)
                .unwrap();
        });
        let (_tx, rx) = oneshot::channel();
        let error = submit(&origin, rx).await.err().unwrap();
        task.join().unwrap();
        assert!(error.contains(expected));
    }
}

#[tokio::test(flavor = "current_thread")]
async fn accumulated_pixels_limit_previews_but_keep_every_prediction() {
    let (origin, task) = serve(|server| {
        let url = create(&server);
        let results: Vec<_> = (0..3)
            .map(|index| {
                json!({
                    "index":index, "pageIndex":0, "smiles":"CCO", "valid":true, "confidence":0.9
                })
            })
            .collect();
        let job =
            json!({"id":ID, "status":"done", "pages":1, "pagesProcessed":1,"results":results});
        next(&server, Method::Get, &url)
            .respond(Response::from_string(job.to_string()))
            .unwrap();
        let png = png_with_dims(4000, 3000);
        let mut seen = HashSet::new();
        loop {
            let req = server
                .recv_timeout(Duration::from_secs(5))
                .unwrap()
                .expect("missing request");
            if req.method() == &Method::Delete && req.url() == url {
                req.respond(Response::empty(204)).unwrap();
                break;
            }
            assert_eq!(req.method(), &Method::Get);
            let idx = crop_index(req.url(), &url).expect("unexpected request path");
            assert!(idx < 3, "unexpected crop index {idx}");
            assert!(seen.insert(idx), "duplicate crop request {idx}");
            let _ = req.respond(Response::from_data(png.clone()));
        }
        assert!(seen.contains(&0) && seen.contains(&1));
    });
    let (_tx, rx) = oneshot::channel();
    let rows = submit(&origin, rx).await.unwrap().results;
    task.join().unwrap();
    assert_eq!(rows.len(), 3);
    assert!(rows[0].crop.is_some() && rows[1].crop.is_some());
    assert!(rows[2].crop.is_none());
    assert_eq!(rows[2].smiles, "CCO");
}

#[tokio::test(flavor = "current_thread")]
async fn concurrent_crop_downloads_finish_faster_than_sequential() {
    const COUNT: usize = 16;
    const DELAY: Duration = Duration::from_millis(80);
    let in_flight = Arc::new(AtomicUsize::new(0));
    let max_in_flight = Arc::new(AtomicUsize::new(0));
    let seen = Arc::new(Mutex::new(HashSet::new()));
    let deleted = Arc::new(AtomicBool::new(false));

    let in_flight_srv = Arc::clone(&in_flight);
    let max_in_flight_srv = Arc::clone(&max_in_flight);
    let seen_srv = Arc::clone(&seen);
    let deleted_srv = Arc::clone(&deleted);
    let job_url = format!("/api/jobs/{ID}");
    let results: Vec<_> = (0..COUNT)
        .map(|index| {
            json!({
                "index": index, "pageIndex": 0, "smiles": format!("C{}", index),
                "valid": true, "confidence": 0.95
            })
        })
        .collect();
    let job_body = json!({
        "id": ID, "status": "done", "pages": 1, "pagesProcessed": 1, "results": results
    })
    .to_string()
    .into_bytes();

    let (origin, task) = serve_concurrent(move |method, path| match (method, path) {
        ("POST", "/api/jobs") => (202, json!({"id": ID}).to_string().into_bytes()),
        ("GET", p) if p == job_url => (200, job_body.clone()),
        ("DELETE", p) if p == job_url => {
            assert_eq!(seen_srv.lock().unwrap().len(), COUNT);
            deleted_srv.store(true, Ordering::SeqCst);
            (204, Vec::new())
        }
        ("GET", p) => {
            let idx = crop_index(p, &job_url).expect("unexpected request path");
            assert!(idx < COUNT, "unexpected crop index {idx}");
            assert!(
                seen_srv.lock().unwrap().insert(idx),
                "duplicate crop request {idx}"
            );
            let active = in_flight_srv.fetch_add(1, Ordering::SeqCst) + 1;
            max_in_flight_srv.fetch_max(active, Ordering::SeqCst);
            std::thread::sleep(DELAY);
            in_flight_srv.fetch_sub(1, Ordering::SeqCst);
            (200, png_with_dims(1 + idx as u32, 1))
        }
        other => panic!("unexpected request {other:?}"),
    });

    let (_tx, rx) = oneshot::channel();
    let started = Instant::now();
    let rows = submit(&origin, rx).await.unwrap().results;
    let elapsed = started.elapsed();
    task.join().unwrap();

    assert!(deleted.load(Ordering::SeqCst));
    // Sequential execution would take at least COUNT * DELAY (1280 ms).
    assert!(
        elapsed < Duration::from_millis(750),
        "expected concurrent crop fetches to finish well under sequential time, took {elapsed:?}"
    );
    let peak = max_in_flight.load(Ordering::SeqCst);
    assert!(
        (2..=CROP_CONCURRENCY).contains(&peak),
        "expected bounded parallelism in 2..={CROP_CONCURRENCY}, observed peak={peak}"
    );
    assert_eq!(rows.len(), COUNT);
    for (idx, row) in rows.iter().enumerate() {
        let expected = format!(
            "data:image/png;base64,{}",
            STANDARD.encode(png_with_dims(1 + idx as u32, 1))
        );
        assert_eq!(row.crop.as_deref(), Some(expected.as_str()));
    }
}

#[tokio::test(flavor = "current_thread")]
async fn invalid_structure_metadata_fails_before_fetching_crops() {
    let (origin, task) = serve(|server| {
        let url = create(&server);
        let job = json!({
            "id": ID, "status": "done", "pages": 1, "pagesProcessed": 1,
            "results": [
                {"index": 0, "pageIndex": 0, "smiles": "CCO", "valid": true, "confidence": 0.9},
                {"index": 1, "pageIndex": 0, "smiles": "C", "valid": true, "confidence": 1.5}
            ]
        });
        next(&server, Method::Get, &url)
            .respond(Response::from_string(job.to_string()))
            .unwrap();
        next(&server, Method::Delete, &url)
            .respond(Response::empty(204))
            .unwrap();
    });
    let (_tx, rx) = oneshot::channel();
    assert_eq!(submit(&origin, rx).await.err().unwrap(), INVALID);
    task.join().unwrap();
}

#[tokio::test(flavor = "current_thread")]
async fn budget_exhaustion_stops_launching_remaining_crops_and_preserves_index_order() {
    const COUNT: usize = 12;
    let seen = Arc::new(Mutex::new(HashSet::new()));
    let deleted = Arc::new(AtomicBool::new(false));
    let seen_srv = Arc::clone(&seen);
    let deleted_srv = Arc::clone(&deleted);
    let job_url = format!("/api/jobs/{ID}");
    let results: Vec<_> = (0..COUNT)
        .map(|index| {
            json!({
                "index": index, "pageIndex": 0, "smiles": format!("C{}", index),
                "valid": true, "confidence": 0.9
            })
        })
        .collect();
    let job_body = json!({
        "id": ID, "status": "done", "pages": 1, "pagesProcessed": 1, "results": results
    })
    .to_string()
    .into_bytes();

    let (origin, task) = serve_concurrent(move |method, path| match (method, path) {
        ("POST", "/api/jobs") => (202, json!({"id": ID}).to_string().into_bytes()),
        ("GET", p) if p == job_url => (200, job_body.clone()),
        ("DELETE", p) if p == job_url => {
            deleted_srv.store(true, Ordering::SeqCst);
            (204, Vec::new())
        }
        ("GET", p) => {
            let idx = crop_index(p, &job_url).expect("unexpected request path");
            assert!(idx < COUNT, "unexpected crop index {idx}");
            seen_srv.lock().unwrap().insert(idx);
            // Delay crop 0 so later crops finish first, testing deterministic commit order.
            if idx == 0 {
                std::thread::sleep(Duration::from_millis(120));
            }
            (200, png_with_dims(4000, 3000))
        }
        other => panic!("unexpected request {other:?}"),
    });

    let (_tx, rx) = oneshot::channel();
    let rows = submit(&origin, rx).await.unwrap().results;
    task.join().unwrap();
    assert!(deleted.load(Ordering::SeqCst));
    let seen = seen.lock().unwrap();
    assert!(seen.contains(&0) && seen.contains(&1));
    assert!(
        seen.len() <= CROP_CONCURRENCY,
        "expected budget exhaustion to stop launching crops beyond initial window, saw {seen:?}"
    );
    assert_eq!(rows.len(), COUNT);
    assert!(rows[0].crop.is_some() && rows[1].crop.is_some());
    for (idx, row) in rows.iter().enumerate().skip(2) {
        assert!(row.crop.is_none(), "expected crop {idx} to be dropped");
        assert_eq!(row.smiles, format!("C{idx}"));
    }
}

#[tokio::test(flavor = "current_thread")]
async fn disconnect_during_crop_downloads_aborts_and_deletes_the_job() {
    let (tx, rx) = oneshot::channel();
    let (origin, task) = serve(move |server| {
        let url = create(&server);
        let results: Vec<_> = (0..4)
            .map(|index| {
                json!({
                    "index": index, "pageIndex": 0, "smiles": "CCO", "valid": true, "confidence": 0.9
                })
            })
            .collect();
        let job = json!({
            "id": ID, "status": "done", "pages": 1, "pagesProcessed": 1, "results": results
        });
        next(&server, Method::Get, &url)
            .respond(Response::from_string(job.to_string()))
            .unwrap();

        let mut cancel_tx = Some(tx);
        let mut held = Vec::new();
        loop {
            let req = server
                .recv_timeout(Duration::from_secs(5))
                .unwrap()
                .expect("missing request");
            if req.method() == &Method::Delete && req.url() == url {
                req.respond(Response::empty(204)).unwrap();
                break;
            }
            assert_eq!(req.method(), &Method::Get);
            assert!(crop_index(req.url(), &url).is_some());
            held.push(req);
            if let Some(sender) = cancel_tx.take() {
                sender.send(()).unwrap();
            }
        }
        drop(held);
    });

    assert_eq!(submit(&origin, rx).await.err().unwrap(), "Cancelled.");
    task.join().unwrap();
}

#[tokio::test(flavor = "current_thread")]
async fn accumulated_bytes_limit_previews_in_index_order() {
    const COUNT: usize = 10;
    let mut big_png = png_with_dims(1, 1);
    big_png.resize(MAX_CROP_BYTES, 0);
    let big_png = Arc::new(big_png);
    let seen = Arc::new(Mutex::new(HashSet::new()));
    let deleted = Arc::new(AtomicBool::new(false));
    let seen_srv = Arc::clone(&seen);
    let deleted_srv = Arc::clone(&deleted);
    let big_png_srv = Arc::clone(&big_png);
    let job_url = format!("/api/jobs/{ID}");
    let results: Vec<_> = (0..COUNT)
        .map(|index| {
            json!({
                "index": index, "pageIndex": 0, "smiles": format!("C{}", index),
                "valid": true, "confidence": 0.9
            })
        })
        .collect();
    let job_body = json!({
        "id": ID, "status": "done", "pages": 1, "pagesProcessed": 1, "results": results
    })
    .to_string()
    .into_bytes();

    let (origin, task) = serve_concurrent(move |method, path| match (method, path) {
        ("POST", "/api/jobs") => (202, json!({"id": ID}).to_string().into_bytes()),
        ("GET", p) if p == job_url => (200, job_body.clone()),
        ("DELETE", p) if p == job_url => {
            deleted_srv.store(true, Ordering::SeqCst);
            (204, Vec::new())
        }
        ("GET", p) => {
            let idx = crop_index(p, &job_url).expect("unexpected request path");
            assert!(idx < COUNT, "unexpected crop index {idx}");
            seen_srv.lock().unwrap().insert(idx);
            if idx == 0 {
                std::thread::sleep(Duration::from_millis(80));
            }
            (200, big_png_srv.as_ref().clone())
        }
        other => panic!("unexpected request {other:?}"),
    });

    let (_tx, rx) = oneshot::channel();
    let rows = submit(&origin, rx).await.unwrap().results;
    task.join().unwrap();
    assert!(deleted.load(Ordering::SeqCst));
    assert!(seen.lock().unwrap().len() <= CROP_CONCURRENCY);
    assert_eq!(rows.len(), COUNT);
    for (idx, row) in rows.iter().enumerate() {
        if idx < 4 {
            assert!(row.crop.is_some(), "expected crop {idx} within 12 MiB cap");
        } else {
            assert!(
                row.crop.is_none(),
                "expected crop {idx} dropped over 12 MiB cap"
            );
        }
        assert_eq!(row.smiles, format!("C{idx}"));
    }
}
