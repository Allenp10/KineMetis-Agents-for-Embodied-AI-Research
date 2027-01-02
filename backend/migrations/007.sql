-- Recordings that are kept out of every search, and sealed test sets. One line says that a
-- campaign repeated its best try on kept recordings. Another says that their test recordings were
-- opened for that same repeat. Each can happen once per campaign, and no line ever changes.
CREATE TABLE openings(
 campaign TEXT NOT NULL,
 step TEXT NOT NULL CHECK(step IN ('repeat','test')),
 data TEXT NOT NULL,
 task TEXT NOT NULL,
 created REAL NOT NULL,
 PRIMARY KEY(campaign,step)
);
CREATE TRIGGER openings_once BEFORE INSERT ON openings
WHEN EXISTS(SELECT 1 FROM openings WHERE campaign=NEW.campaign AND step=NEW.step)
BEGIN SELECT RAISE(ABORT,'already taken'); END;
CREATE TRIGGER openings_in_order BEFORE INSERT ON openings
WHEN NEW.step='test' AND NOT EXISTS(
 SELECT 1 FROM openings WHERE campaign=NEW.campaign AND step='repeat' AND task=NEW.task AND data=NEW.data
)
BEGIN SELECT RAISE(ABORT,'no repeat'); END;
CREATE TRIGGER openings_fixed BEFORE UPDATE ON openings BEGIN SELECT RAISE(ABORT,'immutable'); END;
CREATE TRIGGER openings_kept BEFORE DELETE ON openings BEGIN SELECT RAISE(ABORT,'immutable'); END;
