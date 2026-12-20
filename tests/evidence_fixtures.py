def repeated_waits():
    return {"cross_layer": {"findings": [
        {"category": "sync_contention", "coverage": "full_three_layer",
         "window_start_utc": f"2026-01-01T00:00:0{i}Z", "slow_overlap_request_ids": [i]}
        for i in (1, 2)
    ]}}
