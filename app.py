from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field 
from typing import Dict, Any
import numpy as np 

from jepa.experiment import jepa_world_model_experiment
from utils.vis import save_loss_curve, save_latent_activations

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

app = FastAPI(title = "JEPA world model interactive playground")

@app.get("/health")
def health_check():
    return {"status" : "OK"}

@app.post("/run-experiment", response_model=APIResponse)
def serve_request(config : APIRequest):
    try:
        hyperparams = config.model_dump()
        results = jepa_world_model_experiment(**hyperparams)

        losses = results.get("train_losses", [])

        # render vis into base64 strings for display
        loss_chart = save_loss_curve(losses)
        latent_activations_chart = save_latent_activations(embed_dim=config.embed_dim)

        return{
            "status" : "completed",
            "metrics" : {
                "initial_loss": np.round(float(results['train_losses'][0]), 2),
                "final_loss": np.round(float(results['train_losses'][-1]), 2),
                "collapse_metric": np.round(float(results['collapse_metrics'][-1]), 2),
                "linear_probe_r2": np.round(float(results['probe_r2']), 2),
                "mpc_success_rate": np.round(float(results['success_rate']), 2),
                "mpc_mean_steps": float(results['mean_steps'])
            },
        } 
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    HOST = "127.0.0.1"
    PORT = 8000
    print("Available endpoints : ")
    print(f"http://{HOST}:{PORT}/health [no body]")
    print(f"http://{HOST}:{PORT}/run-experiment")

    uvicorn.run("app:app", host = HOST, port = PORT, reload = True)