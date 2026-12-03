"""Web API around the geospatial routing core in ../geospatial."""

import sys
from contextlib import asynccontextmanager
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # routing imports pyplot (for the CLI plot); never open a window here

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

sys.path.append(str(Path(__file__).resolve().parent.parent / "geospatial"))
import routing

TIMEZONE = "America/Toronto"
data = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # slow, so load once at startup and reuse for every request
    graph, edges_gdf, routing_index, buildings_gdf, trees_gdf = routing.load_data()
    data.update(graph=graph, edges_gdf=edges_gdf, routing_index=routing_index,
                buildings_gdf=buildings_gdf, trees_gdf=trees_gdf)
    yield


app = FastAPI(lifespan=lifespan)
app.add_middleware(GZipMiddleware, minimum_size=1000)


class RouteRequest(BaseModel):
    start_lat: float
    start_lon: float
    end_lat: float
    end_lon: float
    time: str | None = None  # ISO datetime, Toronto local time if no offset; defaults to now


@app.get("/api/health")
def health():
    return {"ok": True}


@app.post("/api/route")
def route(req: RouteRequest):
    if req.time:
        shadow_time = pd.Timestamp(req.time)
        if shadow_time.tzinfo is None:
            shadow_time = shadow_time.tz_localize(TIMEZONE)
    else:
        shadow_time = pd.Timestamp.now(tz=TIMEZONE)

    try:
        report = routing.compute_shadow_aware_route_report(
            **data,
            start_coord=(req.start_lon, req.start_lat),
            end_coord=(req.end_lon, req.end_lat),
            shadow_time=shadow_time,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return JSONResponse(routing.report_to_geojson(report))
