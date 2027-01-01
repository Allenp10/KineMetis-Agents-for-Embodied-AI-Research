CREATE INDEX usage_scope ON records(json_extract(data,'$.agent'),json_extract(data,'$.at')) WHERE kind='usage';
CREATE TABLE simulation_grants(
    id TEXT PRIMARY KEY, protocol TEXT NOT NULL, created REAL NOT NULL,
    task TEXT UNIQUE
);
