CREATE INDEX IF NOT EXISTS task_events ON journal(json_extract(body,'$.task'),seq);
CREATE INDEX IF NOT EXISTS event_type ON journal(json_extract(body,'$.type'),seq);
