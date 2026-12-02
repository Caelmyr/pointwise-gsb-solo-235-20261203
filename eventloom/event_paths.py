"""Observed per-pixel contrast paths, preserving excursions hidden by net accumulation."""
import numpy as np

from .events import packet_from_frame,window


def contrast_path(frame,options):
    packet=packet_from_frame(frame)
    start,end,selected=window(packet,options)
    current=np.zeros(packet.shape)
    minimum=np.zeros(packet.shape)
    maximum=np.zeros(packet.shape)
    variation=np.zeros(packet.shape)
    turns=np.zeros(packet.shape,dtype=np.int32)
    previous=np.zeros(packet.shape,dtype=np.int32)
    count=np.zeros(packet.shape,dtype=np.int32)
    for t,x,y,p in selected:
        step=packet.contrast_on if p>0 else -packet.contrast_off
        if previous[y,x] and previous[y,x]!=p:
            turns[y,x]+=1
        previous[y,x]=p
        count[y,x]+=1
        current[y,x]+=step
        minimum[y,x]=min(minimum[y,x],current[y,x])
        maximum[y,x]=max(maximum[y,x],current[y,x])
        variation[y,x]+=abs(step)
    span=maximum-minimum
    active=(count>0)&~packet.dead
    if packet.coverage(start,end)<end-start:
        active[:]=False
    report={'title':'Observed pixel log-contrast path','window_us':[start,end],
            'statistics':{'active_pixels':int(active.sum()),'polarity_turns':int(turns.sum()),
                          'maximum_observed_log_span':float(span[active].max()) if active.any() else None,
                          'maximum_observed_log_variation':float(variation[active].max()) if active.any() else None,
                          'returned_net_contrast_pixels':int(((abs(current)<1e-9)&(variation>0)&active).sum())},
            'scope':'Only threshold-crossing excursions are measured. Subthreshold motion and missing time remain unresolved.'}
    return report,{'main':span,'support':active,'net_log_increment':current,'total_log_variation':variation,
                   'minimum_log_excursion':minimum,'maximum_log_excursion':maximum,'polarity_turns':turns,
                   'event_count':count}


def active_interval(frame,options):
    packet=packet_from_frame(frame)
    start,end,selected=window(packet,options)
    first=np.full(packet.shape,-1,dtype=np.int64)
    last=np.full(packet.shape,-1,dtype=np.int64)
    on=np.zeros(packet.shape,dtype=np.int32)
    off=np.zeros(packet.shape,dtype=np.int32)
    for t,x,y,p in selected:
        if first[y,x]<0:
            first[y,x]=t
        last[y,x]=t
        if p>0:
            on[y,x]+=1
        else:
            off[y,x]+=1
    present=(first>=0)&~packet.dead
    interval=np.zeros(packet.shape)
    interval[present]=last[present]-first[present]
    complete=packet.coverage(start,end)==end-start
    valid=present&complete
    report={'title':'Observed event-active interval','window_us':[start,end],
            'statistics':{'observed_event_pixels':int(present.sum()),
                          'single_event_pixels':int((((on+off)==1)&present).sum()),
                          'longest_observed_span_us':float(interval[present].max()) if present.any() else None,
                          'complete_recorded_time':complete},
            'scope':'Time between the first and last observed threshold crossing. It does not imply the pixel stayed active between them.'}
    return report,{'main':interval,'support':valid,'first_event_us':first,'last_event_us':last,
                   'positive_count':on,'negative_count':off}
