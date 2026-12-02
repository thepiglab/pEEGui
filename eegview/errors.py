"""Errors that carry an HTTP status (API.md: 400 bad request, 404 unknown dataset or recording, 503 offline)."""

from __future__ import annotations


class ServiceError(Exception):
    status = 500

    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        if status is not None:
            self.status = status


class BadRequest(ServiceError):
    status = 400


class NotFound(ServiceError):
    status = 404


class Offline(ServiceError):
    status = 503
