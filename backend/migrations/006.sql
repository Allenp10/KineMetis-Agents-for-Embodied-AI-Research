CREATE TABLE compute_spans(
 id TEXT PRIMARY KEY,
 task TEXT NOT NULL,
 session TEXT NOT NULL,
 kind TEXT NOT NULL,
 run_id TEXT,
 started REAL NOT NULL,
 wall_seconds REAL NOT NULL DEFAULT 0 CHECK(wall_seconds>=0),
 gpu_slot INTEGER NOT NULL CHECK(gpu_slot IN (0,1)),
 status TEXT NOT NULL,
 samples INTEGER NOT NULL DEFAULT 0,
 utilization_sum REAL NOT NULL DEFAULT 0,
 peak_device_mib INTEGER
);
CREATE INDEX compute_by_task ON compute_spans(task,started);
CREATE INDEX compute_recent ON compute_spans(started DESC);
