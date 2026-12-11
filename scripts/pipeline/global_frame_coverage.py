"""Post-Re-ID observed-frame ratio filter; no inferred observations."""
from fractions import Fraction

FIELDS=["global_id","local_track_ids","observed_frames","total_video_frames",
        "observed_fraction","observed_percent","minimum_fraction","minimum_observed_frames","decision"]

def coverage_filter(groups,observed,total_frames,minimum_fraction):
    """Return retained numbered groups and an audit of every original group.

    Count the union of real observed frames, not span, crop count or overlays.
    Use exact rational comparison at the threshold. Preserve original ID numbers.
    """
    total=int(total_frames)
    threshold=Fraction(str(minimum_fraction))
    if total<=0 or not 0<=threshold<=1:
        raise ValueError("Invalid frame total or coverage threshold")
    minimum=(threshold.numerator*total+threshold.denominator-1)//threshold.denominator
    kept=[];audit=[]
    for n,group in enumerate(groups,1):
        frames=set().union(*(observed[t] for t in group))
        if any(fr<1 or fr>total for fr in frames):
            raise ValueError("Observed frame outside decoded video")
        count=len(frames)
        ok=count>=minimum
        if ok:kept.append((n,group))
        audit.append(dict(global_id=f"G{n:05d}",local_track_ids="|".join(map(str,sorted(group))),
            observed_frames=count,total_video_frames=total,
            observed_fraction=round(count/total,8),observed_percent=round(100*count/total,6),
            minimum_fraction=float(threshold),minimum_observed_frames=minimum,
            decision="KEEP" if ok else "REJECT_LOW_VIDEO_COVERAGE"))
    return kept,audit
