# -*- coding: utf-8 -*-
"""数据层：检测历史记录（SQLite）。"""
import datetime
import json
import os
import sqlite3

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
DB_PATH = os.path.join(DATA_DIR, "history.db")


def _connect():
    os.makedirs(DATA_DIR, exist_ok=True)
    return sqlite3.connect(DB_PATH)


def init_db():
    with _connect() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS records (
                id           INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at   TEXT NOT NULL,
                model        TEXT,
                conf         REAL,
                iou          REAL,
                image_count  INTEGER,
                defect_count INTEGER,
                avg_cost     REAL,
                detail       TEXT
            )
            """
        )


def add_record(model, conf, iou, image_count, defect_count, avg_cost, detail=None):
    with _connect() as conn:
        conn.execute(
            """
            INSERT INTO records
                (created_at, model, conf, iou, image_count, defect_count, avg_cost, detail)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                model,
                float(conf),
                float(iou),
                int(image_count),
                int(defect_count),
                float(avg_cost),
                json.dumps(detail or [], ensure_ascii=False),
            ),
        )


def fetch_records(limit=200):
    with _connect() as conn:
        return conn.execute(
            """
            SELECT id, created_at, model, conf, iou, image_count, defect_count, avg_cost
            FROM records ORDER BY id DESC LIMIT ?
            """,
            (int(limit),),
        ).fetchall()


def clear_records():
    with _connect() as conn:
        conn.execute("DELETE FROM records")
