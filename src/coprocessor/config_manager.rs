// Copyright 2024 TiKV Project Authors. Licensed under Apache-2.0.

//! Coprocessor online config manager.

use std::sync::Arc;

use online_config::{ConfigChange, ConfigManager, ConfigValue, Result as CfgResult};
use tidb_query_executors::runner::OperatorQuota;
use tikv_util::{config::ReadableSize, memory::MemoryQuota};

pub(super) struct CopConfigManager {
    memory_quota: Arc<MemoryQuota>,
    tiforth_memory_quota: OperatorQuota,
}

impl CopConfigManager {
    pub fn new(memory_quota: Arc<MemoryQuota>, tiforth_memory_quota: OperatorQuota) -> Self {
        Self {
            memory_quota,
            tiforth_memory_quota,
        }
    }
}

impl ConfigManager for CopConfigManager {
    fn dispatch(&mut self, mut change: ConfigChange) -> CfgResult<()> {
        let mut update = |key: &str| -> Option<usize> {
            let Some(value) = change.remove(key).filter(|v| *v != ConfigValue::None) else {
                return None;
            };
            let cap: ReadableSize = value.into();
            Some(cap.0 as usize)
        };
        if let Some(size) = update("end_point_memory_quota") {
            self.memory_quota.set_capacity(size);
        }
        if let Some(size) = update("end_point_tiforth_memory_quota") {
            self.tiforth_memory_quota.set_capacity(size);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resize_does_not_move_outstanding_charges() {
        let admission = Arc::new(MemoryQuota::new(100));
        let operators = Arc::new(MemoryQuota::new(200));
        let mut manager = CopConfigManager::new(admission.clone(), operators.clone().into());
        operators.alloc(75).unwrap();
        let mut change = ConfigChange::default();
        change.insert(
            "end_point_tiforth_memory_quota".into(),
            ConfigValue::Size(50),
        );
        manager.dispatch(change).unwrap();
        assert_eq!((admission.capacity(), admission.in_use()), (100, 0));
        assert_eq!((operators.capacity(), operators.in_use()), (50, 75));
        assert!(operators.alloc(1).is_err());
        operators.free(75);
        operators.alloc(50).unwrap();
        let mut change = ConfigChange::default();
        change.insert("end_point_memory_quota".into(), ConfigValue::Size(1));
        manager.dispatch(change).unwrap();
        assert_eq!(admission.capacity(), 1);
        assert_eq!((operators.capacity(), operators.in_use()), (50, 50));
        operators.free(50);
    }
}
