"""Planning scenario only, distinct from the AI observed inventory."""
import csv
import json
from .model_profile import write_json_atomic

METHOD="harvest-planning-v1"
FACTOR=7
NOTE=("Approximate planning scenario, not a guaranteed harvest or validated biological forecast. "
      "The month windows and seven fruits per detected flower structure are project assumptions. "
      "A detected flower structure is assumed to represent one inflorescence; this has not been independently validated. "
      "Uncertain objects are excluded. Error can arise from detection, classification, Re-ID, flowering, fruit drop and growing conditions. "
      "No statistical error interval has been established.")

def forecast(summary,origin="new_job"):
    keys=("mature_coconut_unique","young_coconut_unique","coconut_flower_structures_unique","uncertain_global_ids")
    values=[summary.get(k) for k in keys]
    if any(type(v) is not int or v<0 for v in values):
        raise ValueError("Forecast requires nonnegative integer inventory counts")
    m,y,f,u=values
    return dict(method=METHOD,origin=origin,flower_factor=FACTOR,observed_fruit=m+y,flower_structures=f,
                uncertain_excluded=u,estimated_total=m+y+f*FACTOR,
                windows=[dict(months="1–2",source="Mature",observed=m,multiplier=1,estimated_fruits=m),
                         dict(months="3–4",source="Young",observed=y,multiplier=1,estimated_fruits=y),
                         dict(months="5–6",source="Flower structures",observed=f,multiplier=FACTOR,estimated_fruits=f*FACTOR)],
                note=NOTE)

def save_forecast(final):
    data=forecast(json.loads((final/"yield_summary.json").read_text(encoding="utf-8")))
    write_json_atomic(final/"harvest_forecast.json",data)
    with (final/"harvest_forecast.csv").open("w",newline="",encoding="utf-8") as f:
        fields=["method","months","source","observed","multiplier","estimated_fruits","note"]
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for row in data["windows"]:w.writerow(dict(method=METHOD,**row,note=NOTE))
    return data
