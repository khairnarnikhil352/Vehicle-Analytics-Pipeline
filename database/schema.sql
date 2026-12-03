-- Phase 3: PostgreSQL schema for vehicle line-crossing events

CREATE TABLE IF NOT EXISTS vehicle_events (
    id BIGSERIAL PRIMARY KEY,
    vehicle_id BIGINT NOT NULL,
    vehicle_label VARCHAR(64) NOT NULL,
    vehicle_color VARCHAR(64) NOT NULL,
    timestamp TIMESTAMPTZ NOT NULL,
    direction VARCHAR(3) NOT NULL CHECK (direction IN ('IN', 'OUT'))
);

CREATE INDEX IF NOT EXISTS idx_vehicle_events_timestamp
    ON vehicle_events (timestamp DESC);

CREATE INDEX IF NOT EXISTS idx_vehicle_events_color
    ON vehicle_events (vehicle_color);
