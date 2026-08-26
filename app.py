from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field 
from typing import List, Dict, Any
import numpy as np 
import torch 

from jepa.experiment import jepa_world_model_experiment
from utils.loss_curve import plot_loss_curve, plot_latent_activations

class APIRequest(BaseModel):
    room_size: int = Field(default = 6, ge=4, le=10)
    agent_size: int = Field(default = 1)
    embed_dim: int = Field(default = 16)
    n_train_transitions: int = Field(default=512, ge=100, le=2000)
    n_epochs: int = Field(default=1500, ge=100, le=3000)
    batch_size: int = Field(default=32)
    n_probe_samples: int = Field(default = 512)
    n_eval_episodes: int = Field(default = 10)
    max_steps: int = Field(default = 20)
    n_sequences: int = Field(default = 64)
    horizon: int = Field(default = 5)

class APIResponse(BaseModel):
    status : str
    metrics: Dict[str, Any]
    visualizations: Dict[str, Any]

app = FastAPI(title = "JEPA world model interactive playground")

app.get("/health")
def health_check():
    return {"status" : "OK"}

app.post("/run-experiment", response_model = APIResponse)
def serve_request(config : APIRequest):
    try:
        hyperparams = config.model_dump()
        results = jepa_world_model_experiment(**hyperparams)

        losses = results.get("train_losses", [])

        # render vis into base64 strings for display
        loss_chart_b64 = plot_loss_curve(losses)
        latent_chart_b64 = plot_latent_activations(embed_dim=config.embed_dim)

        return{
            "status" : "completed",
            "metrics" : {
                "initial_loss": float(results['train_losses'][0]),
                "final_loss": float(results['train_losses'][-1]),
                "collapse_metric": float(results['collapse_metrics'][-1]),
                "linear_probe_r2": float(results['probe_r2']),
                "mpc_success_rate": float(results['success_rate']),
                "mpc_mean_steps": float(results['mean_steps'])
            },
            "visualizations" : {
                "loss_curve_b64": loss_chart_b64,
                "latent_activations_b64": latent_chart_b64
            }
        } 
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))