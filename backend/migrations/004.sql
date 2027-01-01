CREATE INDEX memory_recent ON records(json_extract(data,'$.at') DESC,id DESC) WHERE kind='memory';
