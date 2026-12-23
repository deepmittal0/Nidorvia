"""Historical audit only. Never apply individual scores to access decisions."""

import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score


def audit(path):
    d = pd.read_csv(path, dtype={"PatientId": str})
    scheduled = pd.to_datetime(d.ScheduledDay, utc=True).dt.normalize()
    visit = pd.to_datetime(d.AppointmentDay, utc=True).dt.normalize()
    x = pd.DataFrame(
        dict(
            lead=(visit - scheduled).dt.days,
            weekday=visit.dt.weekday,
            booked=scheduled.dt.weekday,
        )
    )
    ok = (x.lead >= 0) & d["No-show"].isin(["Yes", "No"])
    cutoff = visit[ok].quantile(0.75)
    a = ok & (visit < cutoff)
    b = ok & (scheduled >= cutoff) & ~d.PatientId.isin(d.PatientId[a])
    y = (d["No-show"] == "Yes").astype(int)
    m = HistGradientBoostingClassifier(random_state=13, max_iter=40).fit(x[a], y[a])
    score = m.predict_proba(x[b])[:, 1]
    return dict(
        rows=len(d),
        train=int(a.sum()),
        held_out=int(b.sum()),
        cutoff=str(cutoff.date()),
        prevalence=round(float(y[b].mean()), 4),
        roc_auc=round(roc_auc_score(y[b], score), 4),
        average_precision=round(average_precision_score(y[b], score), 4),
    )


if __name__ == "__main__":
    Path("outputs/visits.json").write_text(json.dumps(audit(sys.argv[1]), indent=2))
