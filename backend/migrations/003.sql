CREATE TABLE policies (
    id TEXT PRIMARY KEY,
    task TEXT NOT NULL,
    run TEXT NOT NULL,
    step INTEGER NOT NULL,
    created REAL NOT NULL,
    data TEXT NOT NULL,
    UNIQUE(run,step)
);
CREATE INDEX policies_recent ON policies(created DESC, id DESC);
CREATE TRIGGER immutable_policy_update BEFORE UPDATE ON policies BEGIN SELECT RAISE(ABORT,'immutable'); END;
CREATE TRIGGER immutable_policy_delete BEFORE DELETE ON policies BEGIN SELECT RAISE(ABORT,'immutable'); END;
