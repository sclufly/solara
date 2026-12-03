"""Web API around the geospatial routing core in ../geospatial."""

import io
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from fastapi import FastAPI
from fastapi.responses import Response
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

    report = routing.compute_shadow_aware_route_report(
        **data,
        start_coord=(req.start_lon, req.start_lat),
        end_coord=(req.end_lon, req.end_lat),
        shadow_time=shadow_time,
    )
    fig, _ = routing.plot_shadow_route_report(report)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    return Response(content=buf.getvalue(), media_type="image/png")
