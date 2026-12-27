-- Smart Study Planner · MySQL 8.0 初始化脚本
CREATE DATABASE IF NOT EXISTS `smart_study_planner`
  CHARACTER SET utf8mb4
  COLLATE utf8mb4_unicode_ci;

USE `smart_study_planner`;

CREATE TABLE IF NOT EXISTS `syllabus_docs` (
  `id` VARCHAR(64) NOT NULL PRIMARY KEY,
  `filename` VARCHAR(255) NOT NULL,
  `course` VARCHAR(128) NOT NULL,
  `content` MEDIUMTEXT NOT NULL,
  `chunk_count` INT NOT NULL DEFAULT 0,
  `created_at` DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  INDEX `idx_syllabus_course` (`course`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS `schedule_versions` (
  `id` INT NOT NULL AUTO_INCREMENT PRIMARY KEY,
  `version_label` VARCHAR(32) NOT NULL,
  `engine` VARCHAR(64) NOT NULL,
  `mode` VARCHAR(32) NOT NULL,
  `user_query` TEXT NOT NULL,
  `max_daily_hours` FLOAT NOT NULL DEFAULT 4.0,
  `fixed_slots_json` MEDIUMTEXT NOT NULL,
  `blocks_json` MEDIUMTEXT NOT NULL,
  `conflicts_json` MEDIUMTEXT NOT NULL,
  `trace_json` MEDIUMTEXT NOT NULL,
  `retry_count` INT NOT NULL DEFAULT 0,
  `created_at` DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;
