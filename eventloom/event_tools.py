"""Direct, bounded event-image measurements on the retained original event stream."""
import numpy as np
from scipy.ndimage import gaussian_filter

from .events import arrays, count_image, packet_from_frame, window, is_packet
from .values import integer, sequence, value_range


def packet_ledger(frame,options):
    packet=packet_from_frame(frame)
    on,off=count_image(packet)
    times=packet.data[:,0]
    report={'title':'Original event sensor ledger','packet':packet.report(),
            'statistics':{'ON_events':int(on.sum()),'OFF_events':int(off.sum()),
                          'active_pixels':int(((on+off)>0).sum()),
                          'first_event_us':int(times[0]) if len(times) else None,
                          'last_event_us':int(times[-1]) if len(times) else None}}
    return report,arrays(packet,on-off,complete=False)


def signed_accumulation(frame,options):
    packet=packet_from_frame(frame)
    start,end,selected=window(packet,options)
    on,off=count_image(packet,selected)
    observed=packet.coverage(start,end)
    output=arrays(packet,on-off,{'positive_count':on,'negative_count':off},complete=False)
    if observed<end-start:
        output['support'][:]=False
    return {'title':'Signed event image','window_us':[start,end],
            'packet':packet.report(),'statistics':{'ON_events':int(on.sum()),'OFF_events':int(off.sum()),
            'event_pixels':int(((on+off)>0).sum()),'observed_microseconds':observed},
            'meaning':'Per-pixel ON count minus OFF count; an empty observed pixel is distinct from missing time.'},output


def polarity_balance(frame,options):
    packet=packet_from_frame(frame)
    start,end,selected=window(packet,options)
    on,off=count_image(packet,selected)
    total=on+off
    balance=np.divide(on-off,total,out=np.zeros(packet.shape),where=total>0)
    valid=(total>0)&~packet.dead
    if packet.coverage(start,end)<end-start:
        valid[:]=False
    return {'title':'Original polarity balance','window_us':[start,end],
            'statistics':{'active_pixels':int((total>0).sum()),
                          'ON_fraction':float(on.sum()/total.sum()) if total.sum() else None}},\
           {'main':balance,'support':valid,'positive_count':on,'negative_count':off}


def time_surface(frame,options):
    packet=packet_from_frame(frame)
    start,end,selected=window(packet,options)
    decay=value_range(options.get('decay_us',2500),'Event time decay (µs)',1,10**9)
    last=np.full(packet.shape,-1,dtype=np.int64)
    polarity=np.zeros(packet.shape,dtype=np.int64)
    for t,x,y,p in selected:
        last[y,x]=t
        polarity[y,x]=p
    measured=(last>=0)&~packet.dead
    surface=np.zeros(packet.shape)
    surface[measured]=np.exp(-(end-last[measured])/decay)
    return {'title':'Measured event time surface','window_us':[start,end],
            'statistics':{'event_pixels':int(measured.sum()),'decay_microseconds':decay,
            'newest_observed_event_us':int(last[measured].max()) if measured.any() else None},
            'scope':'Latest measured event at each source pixel. Missing times are recorded in the packet ledger.'},\
           {'main':surface,'support':measured,'last_event_us':last,'latest_polarity':polarity}


def activity_rate(frame,options):
    packet=packet_from_frame(frame)
    start,end,selected=window(packet,options)
    sigma=value_range(options.get('spatial_sigma_px',2),'Rate smoothing radius',0,20)
    on,off=count_image(packet,selected)
    duration=packet.coverage(start,end)
    density=on+off
    if sigma>0:
        density=gaussian_filter(density,sigma=sigma,mode='constant')
    rate=density*10**6/max(1,duration)
    report={'title':'Observed spatial event rate','window_us':[start,end],
            'statistics':{'observed_duration_us':duration,'events':len(selected),
                          'mean_observed_events_per_second_per_pixel':float(rate[~packet.dead].mean()) if (~packet.dead).any() else None},
            'scope':'Rate over recorded time only; camera gaps are excluded from the denominator.'}
    output=arrays(packet,rate,complete=False)
    if duration==0:
        output['support'][:]=False
    return report,output


def logarithmic_increment(frame,options):
    packet=packet_from_frame(frame)
    start,end,selected=window(packet,options)
    on,off=count_image(packet,selected)
    delta=on*packet.contrast_on-off*packet.contrast_off
    complete=packet.coverage(start,end)==end-start
    output=arrays(packet,delta,{'positive_count':on,'negative_count':off},complete=False)
    output['support']&=complete
    return {'title':'Threshold-weighted log-light increment','window_us':[start,end],
            'packet':packet.report(),'statistics':{'minimum_log_change':float(delta.min()),
            'maximum_log_change':float(delta.max()),'complete_recorded_time':complete},
            'scope':'Measured threshold crossings. The remaining subthreshold contrast is unresolved.'},output


def anchored_image(event_frame,reference,options):
    packet=packet_from_frame(event_frame)
    if is_packet(reference.original):
        from .values import InputError
        raise InputError('Use an original intensity photograph as the brightness anchor.')
    if reference.shape!=packet.shape:
        from .values import InputError
        raise InputError('The reference photograph and event sensor must have the same original pixel grid.')
    start,end,selected=window(packet,options)
    on,off=count_image(packet,selected)
    anchor_code=reference.rgb.astype(float).mean(axis=2)
    positive=anchor_code>0
    log_initial=np.log(np.maximum(anchor_code,1e-9))
    delta=on*packet.contrast_on-off*packet.contrast_off
    log_image=log_initial+delta
    limit=value_range(options.get('display_code_max',255),'Display saturation code',1,65535)
    reconstructed=np.exp(np.minimum(log_image,np.log(limit)))
    supported=reference.valid&~packet.dead&positive
    if packet.coverage(start,end)<end-start:
        supported[:]=False
    return {'title':'Reference-anchored event image','window_us':[start,end],
            'statistics':{'supported_pixels':int(supported.sum()),
                          'display_clipped_pixels':int(((log_image>np.log(limit))&supported).sum()),
                          'ON_log_threshold':packet.contrast_on,'OFF_log_threshold':packet.contrast_off},
            'scope':'The reference supplies brightness at the beginning of this time window. Event crossings update its log intensity; subthreshold residual remains unknown.'},\
           {'main':log_image,'support':supported,'anchor_code':anchor_code,'display_code':reconstructed,
            'positive_count':on,'negative_count':off}


def source_time_trace(frame,options):
    packet=packet_from_frame(frame)
    x=integer(options.get('pixel_x',70),'Original event column',0,packet.width-1)
    y=integer(options.get('pixel_y',55),'Original event row',0,packet.height-1)
    radius=integer(options.get('pixel_radius',0),'Source neighborhood radius',0,10)
    start,end,selected=window(packet,options)
    keep=(abs(selected[:,1]-x)<=radius)&(abs(selected[:,2]-y)<=radius)
    observed=selected[keep]
    if len(observed)>15000:
        from .values import InputError
        raise InputError('Narrow this source trace to at most 15,000 original events.')
    cumulative=0.
    trace=[]
    for t,px,py,p in observed:
        cumulative+=packet.contrast_on if p>0 else -packet.contrast_off
        trace.append({'t_us':int(t),'x':int(px),'y':int(py),'polarity':int(p),'cumulative_log_crossing':cumulative})
    on,off=count_image(packet,observed)
    mask=np.zeros(packet.shape,dtype=bool)
    mask[max(0,y-radius):min(packet.height,y+radius+1),max(0,x-radius):min(packet.width,x+radius+1)]=True
    report={'title':'Original pixel event timeline','source_centre':[x,y],'source_radius':radius,
            'window_us':[start,end],'events':trace,
            'statistics':{'selected_events':len(trace),'total_log_crossing':cumulative},
            'scope':'A neighborhood trace sums its pixels; only radius zero denotes one physical pixel.'}
    return report,arrays(packet,on-off,{'selection':mask&~packet.dead},complete=False)


def refractory_read(frame,options):
    packet=packet_from_frame(frame)
    interval=integer(options.get('refractory_us',250),'Per-pixel refractory interval',0,10**9)
    last=np.full(packet.shape,-10**15,dtype=np.int64)
    accepted=[]
    dropped=[]
    for record in packet.data:
        t,x,y,p=record
        if t-last[y,x]>=interval:
            accepted.append(record)
            last[y,x]=t
        else:
            dropped.append(record)
    kept=np.asarray(accepted,dtype=np.int64).reshape((-1,4))
    omitted=np.asarray(dropped,dtype=np.int64).reshape((-1,4))
    on,off=count_image(packet,kept)
    gone_on,gone_off=count_image(packet,omitted)
    return {'title':'Explicit refractory event selection','interval_us':interval,
            'statistics':{'original_events':len(packet.data),'kept_events':len(kept),'omitted_events':len(omitted)},
            'scope':'A declared temporal selection, not a claim that omitted sensor events were false.'},\
           arrays(packet,on-off,{'omitted_count':gone_on+gone_off},complete=False)


def neighbour_support(frame,options):
    packet=packet_from_frame(frame)
    interval=integer(options.get('support_us',750),'Previous-neighbour time interval',1,10**8)
    radius=integer(options.get('neighbour_radius',1),'Neighbour radius',1,5)
    minimum=integer(options.get('minimum_neighbours',1),'Required prior neighbours',1,(2*radius+1)**2-1)
    last=np.full(packet.shape,-10**15,dtype=np.int64)
    supported=[]
    unsupported=[]
    for record in packet.data:
        t,x,y,p=record
        y0,y1=max(0,y-radius),min(packet.height,y+radius+1)
        x0,x1=max(0,x-radius),min(packet.width,x+radius+1)
        nearby=(last[y0:y1,x0:x1]>=t-interval)&(last[y0:y1,x0:x1]<=t)
        nearby[y-y0,x-x0]=False
        if int(nearby.sum())>=minimum:
            supported.append(record)
        else:
            unsupported.append(record)
        last[y,x]=t
    kept=np.asarray(supported,dtype=np.int64).reshape((-1,4))
    other=np.asarray(unsupported,dtype=np.int64).reshape((-1,4))
    on,off=count_image(packet,kept)
    other_on,other_off=count_image(packet,other)
    return {'title':'Measured prior-neighbour event support',
            'statistics':{'supported_events':len(kept),'no_prior_support_events':len(other)},
            'scope':'Prior measured event support is directional in time. It does not prove a physical scene origin.'},\
           arrays(packet,on-off,{'unsupported_count':other_on+other_off},complete=False)
