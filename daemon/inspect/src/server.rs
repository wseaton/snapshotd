//! Local HTTP server for the browser UI (`snapshotd inspect --serve`), plus
//! self-contained HTML export (`snapshotd inspect --html`).

use std::collections::BTreeMap;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{Context, Result};
use http_body_util::Full;
use hyper::body::{Bytes, Incoming};
use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper::{Method, Request, Response, StatusCode, header};
use hyper_util::rt::TokioIo;
use tokio::net::TcpListener;

use crate::report::{self, SnapshotReport};

pub const UI_HTML: &str = include_str!("../ui/index.html");
const EMBED_PLACEHOLDER: &str = "__EMBEDDED_REPORT_JSON__";

/// Produce a self-contained single-file HTML document with `report` baked in.
pub fn render_standalone_html(report: &SnapshotReport) -> Result<String> {
    let json = serde_json::to_string(report)?.replace("</", "<\\/");
    Ok(UI_HTML.replacen(EMBED_PLACEHOLDER, &json, 1))
}

struct ServerState {
    report_json: Bytes,
    source_path: String,
    image_dir: Option<PathBuf>,
}

/// Bind `addr` and serve the browser UI and `/api/*` endpoints until Ctrl-C.
pub async fn serve(
    addr: SocketAddr,
    report: SnapshotReport,
    image_dir: Option<PathBuf>,
) -> Result<()> {
    let report_json = Bytes::from(serde_json::to_vec(&report)?);
    let state = Arc::new(ServerState {
        report_json,
        source_path: report.source_path,
        image_dir,
    });

    let listener = TcpListener::bind(addr)
        .await
        .with_context(|| format!("bind {addr}"))?;
    let local = listener.local_addr()?;
    eprintln!("snapshotd inspect UI listening on http://{local}");
    if state.image_dir.is_some() {
        eprintln!("  live page probing enabled (/api/probe)");
    }
    eprintln!("  press Ctrl-C to stop");

    loop {
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {
                eprintln!("\nshutting down");
                break;
            }
            accepted = listener.accept() => {
                let (stream, _) = accepted?;
                let io = TokioIo::new(stream);
                let state = Arc::clone(&state);
                tokio::spawn(async move {
                    let service = service_fn(move |req| {
                        let state = Arc::clone(&state);
                        async move { Ok::<_, std::convert::Infallible>(handle(req, &state)) }
                    });
                    let _ = http1::Builder::new().serve_connection(io, service).await;
                });
            }
        }
    }
    Ok(())
}

fn handle(req: Request<Incoming>, state: &ServerState) -> Response<Full<Bytes>> {
    if req.method() != Method::GET {
        return text_response(StatusCode::METHOD_NOT_ALLOWED, "method not allowed");
    }
    match req.uri().path() {
        "/" | "/index.html" => Response::builder()
            .status(StatusCode::OK)
            .header(header::CONTENT_TYPE, "text/html; charset=utf-8")
            .body(Full::new(Bytes::from_static(UI_HTML.as_bytes())))
            .unwrap(),
        "/api/report" => Response::builder()
            .status(StatusCode::OK)
            .header(header::CONTENT_TYPE, "application/json")
            .body(Full::new(state.report_json.clone()))
            .unwrap(),
        "/api/health" => {
            let body = serde_json::json!({
                "live": state.image_dir.is_some(),
                "path": state.source_path,
            });
            json_response(StatusCode::OK, &body)
        }
        "/api/probe" => {
            let Some(image_dir) = &state.image_dir else {
                return text_response(
                    StatusCode::BAD_REQUEST,
                    "live page probing requires inspecting a checkpoint directory on disk",
                );
            };
            let params = parse_query(req.uri().query().unwrap_or(""));
            let pid = params.get("pid").and_then(|v| v.parse::<u32>().ok());
            let start = params.get("start").and_then(|v| parse_u64(v));
            let end = params.get("end").and_then(|v| parse_u64(v));
            let (Some(pid), Some(start), Some(end)) = (pid, start, end) else {
                return text_response(
                    StatusCode::BAD_REQUEST,
                    "expected query parameters pid, start, and end",
                );
            };
            match report::probe_vma(image_dir, pid, start, end) {
                Ok(probe) => json_response(StatusCode::OK, &probe),
                Err(error) => {
                    text_response(StatusCode::INTERNAL_SERVER_ERROR, &format!("{error:#}"))
                }
            }
        }
        _ => text_response(StatusCode::NOT_FOUND, "not found"),
    }
}

fn parse_query(query: &str) -> BTreeMap<String, String> {
    query
        .split('&')
        .filter_map(|pair| {
            let (k, v) = pair.split_once('=')?;
            Some((k.to_string(), v.to_string()))
        })
        .collect()
}

fn parse_u64(text: &str) -> Option<u64> {
    if let Some(hex) = text.strip_prefix("0x").or_else(|| text.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16).ok()
    } else {
        text.parse().ok()
    }
}

fn json_response(status: StatusCode, value: &impl serde::Serialize) -> Response<Full<Bytes>> {
    let bytes = serde_json::to_vec(value).unwrap_or_else(|_| b"{}".to_vec());
    Response::builder()
        .status(status)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Full::new(Bytes::from(bytes)))
        .unwrap()
}

fn text_response(status: StatusCode, body: &str) -> Response<Full<Bytes>> {
    Response::builder()
        .status(status)
        .header(header::CONTENT_TYPE, "text/plain; charset=utf-8")
        .body(Full::new(Bytes::from(body.as_bytes().to_vec())))
        .unwrap()
}
