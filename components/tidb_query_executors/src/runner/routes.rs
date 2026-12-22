// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! Observe successful DAG executor opens. The physical ID in TiKV is the
//! executor's slot in the execution summary. It exists even when TiDB omits
//! every executor_id, and survives a new request for the next page.

use std::{
    borrow::Cow,
    sync::{Arc, Mutex},
};

use serde_json::{Value, json};
use tipb::ExecType;

/// Scope a capture to one SQL statement and storage fragment. Share the same
/// capture for all pages. Independent fragments use different names even if
/// they happen to have the same executor IDs.
#[derive(Clone)]
pub struct RouteCapture(Arc<Capture>);

struct Capture {
    stmt: String,
    fragment: String,
    opens: Mutex<Vec<Value>>,
}

impl RouteCapture {
    pub fn new(stmt: String, fragment: String) -> Self {
        Self(Arc::new(Capture {
            stmt,
            fragment,
            opens: Mutex::new(Vec::new()),
        }))
    }

    pub fn take(&self) -> Vec<Value> {
        std::mem::take(&mut *self.0.opens.lock().unwrap())
    }
}

#[derive(Clone, Default)]
pub(crate) struct Routes {
    enabled: bool,
    capture: Option<RouteCapture>,
}

pub(super) enum Engine {
    Host,
    PageForward { limit: u64, paging_size: u64 },
    Tiforth,
    Native(Cow<'static, str>),
    Unknown(crate::tiforth_resolved::UnknownId),
}

impl Engine {
    pub(super) fn native(reason: &'static str) -> Self {
        Self::Native(reason.into())
    }
}

impl Routes {
    pub(super) fn new(enabled: bool, capture: Option<RouteCapture>) -> Self {
        Self { enabled, capture }
    }

    pub(crate) fn scan(&self, slot: usize, tp: ExecType) {
        self.open(slot, tp, Engine::Host);
    }

    pub(super) fn open(&self, slot: usize, tp: ExecType, engine: Engine) {
        let switch = if self.enabled { "on" } else { "off" };
        let mut forward = None;
        let mut cause = None;
        let (name, reason) = match engine {
            Engine::Host => ("host", None),
            Engine::PageForward { limit, paging_size } => {
                debug_assert_eq!(tp, ExecType::TypeTopN);
                debug_assert!(limit > paging_size);
                forward = Some((limit, paging_size));
                ("host", None)
            }
            Engine::Tiforth => {
                debug_assert!(self.enabled);
                ("tiforth", None)
            }
            Engine::Unknown(id) => {
                debug_assert!(self.enabled);
                cause = Some(id);
                ("native", Some("K36".into()))
            }
            Engine::Native(reason) => (
                "native",
                Some(if self.enabled {
                    reason
                } else {
                    "switch_off".into()
                }),
            ),
        };
        if let Some(capture) = &self.capture {
            let suffix = if forward.is_some() {
                "/page-forward"
            } else {
                ""
            };
            let mut row = json!({
                "host": "tikv",
                "stmt": capture.0.stmt,
                "plan_id": format!("{}/{slot}{suffix}", capture.0.fragment),
                "operator": format!("{tp:?}"),
                "switch": switch,
                "engine": name,
            });
            if let Some((limit, paging_size)) = forward {
                row["limit"] = limit.into();
                row["paging_size"] = paging_size.into();
            }
            if let Some(code) = reason {
                row["reason"] = Value::String(code.into_owned());
            }
            if let Some(id) = cause {
                row["cause"] = Value::String(id.to_string());
            }
            capture.0.opens.lock().unwrap().push(row);
        } else {
            // A normal storage request has no replay case ID. Keep its
            // observation in the request log without inventing an SQL ID.
            if let Some((limit, paging_size)) = forward {
                tikv_util::debug!("DAG executor opened"; "host" => "tikv",
                    "plan_id" => %format_args!("{slot}/page-forward"), "operator" => ?tp,
                    "switch" => switch, "engine" => name, "limit" => limit, "paging_size" => paging_size);
            } else if let Some(id) = cause {
                tikv_util::debug!("DAG executor opened"; "host" => "tikv",
                    "plan_id" => slot, "operator" => ?tp, "switch" => switch,
                    "engine" => name, "reason" => "K36", "cause" => %id);
            } else if let Some(code) = reason {
                tikv_util::debug!("DAG executor opened"; "host" => "tikv",
                    "plan_id" => slot, "operator" => ?tp, "switch" => switch,
                    "engine" => name, "reason" => %code);
            } else {
                tikv_util::debug!("DAG executor opened"; "host" => "tikv",
                    "plan_id" => slot, "operator" => ?tp, "switch" => switch, "engine" => name);
            }
        }
    }
}
