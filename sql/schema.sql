-- Civic Complaint Management System -- MySQL schema
-- Run this manually if you prefer explicit DDL over SQLAlchemy's auto-create
-- (Base.metadata.create_all), e.g. for a production database with a
-- dedicated DBA-managed migration process.

CREATE DATABASE IF NOT EXISTS civic_complaints
  CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;

USE civic_complaints;

CREATE TABLE IF NOT EXISTS complaints (
    id                      INT AUTO_INCREMENT PRIMARY KEY,
    citizen_name            VARCHAR(120) NOT NULL,
    citizen_contact         VARCHAR(120),
    location                VARCHAR(255) NOT NULL,
    text                    TEXT NOT NULL,

    department              VARCHAR(120) NOT NULL,
    department_confidence   FLOAT NOT NULL DEFAULT 0,

    priority                VARCHAR(20) NOT NULL,
    priority_score          FLOAT NOT NULL DEFAULT 0,

    urgency_keyword_count   INT DEFAULT 0,
    negativity_score        FLOAT DEFAULT 0,
    recurrence_count        INT DEFAULT 0,

    status                  ENUM('Open','In Progress','Resolved','Closed') NOT NULL DEFAULT 'Open',
    resolution_notes        TEXT,
    is_department_overridden BOOLEAN DEFAULT FALSE,

    faiss_id                INT,

    created_at              DATETIME DEFAULT CURRENT_TIMESTAMP,
    updated_at              DATETIME DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    resolved_at             DATETIME NULL,

    INDEX idx_department (department),
    INDEX idx_priority (priority),
    INDEX idx_status (status),
    INDEX idx_created_at (created_at)
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS complaint_feedback (
    id                      INT AUTO_INCREMENT PRIMARY KEY,
    complaint_id            INT NOT NULL,
    correct_department      VARCHAR(120),
    correct_priority        VARCHAR(20),
    citizen_satisfaction    TINYINT,
    comments                TEXT,
    created_at              DATETIME DEFAULT CURRENT_TIMESTAMP,

    CONSTRAINT fk_feedback_complaint
        FOREIGN KEY (complaint_id) REFERENCES complaints(id)
        ON DELETE CASCADE
) ENGINE=InnoDB;
