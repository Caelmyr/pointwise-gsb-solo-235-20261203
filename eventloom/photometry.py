"""Direct interval checks of declared event thresholds and independent brightness images."""
import numpy as np

from .events import packet_from_frame,window,count_image,is_packet
from .values import InputError,value_range


def anchor_bounds(frames,options):
    event_frame,initial,final=frames
    packet=packet_from_frame(event_frame)
    if is_packet(initial.original) or is_packet(final.original):
        raise InputError('Brightness anchors must be original intensity images, not rendered event packets.')
    if initial.shape!=packet.shape or final.shape!=packet.shape:
        raise InputError('Both brightness images must have the event sensor original dimensions.')
    start,end,selected=window(packet,options)
    on,off=count_image(packet,selected)
    half=value_range(options.get('brightness_half_code',.5),'Brightness code half interval',0,2)
    before=initial.rgb.astype(float).mean(axis=2)
    after=final.rgb.astype(float).mean(axis=2)
    valid=initial.valid&final.valid&~packet.dead&(before>half)&(after>half)
    if packet.coverage(start,end)<end-start:
        valid[:]=False
    delta=on*packet.contrast_on-off*packet.contrast_off
    initial_low=np.log(np.maximum(before-half,1e-12))
    initial_high=np.log(np.maximum(before+half,1e-12))
    final_low=np.log(np.maximum(after-half,1e-12))
    final_high=np.log(np.maximum(after+half,1e-12))
    predicted_low=initial_low+delta-packet.contrast_off
    predicted_high=initial_high+delta+packet.contrast_on
    lower=np.maximum(predicted_low,final_low)
    upper=np.minimum(predicted_high,final_high)
    agrees=(lower<=upper)&valid
    differs=(lower>upper)&valid
    slack=upper-lower
    report={'title':'Independent brightness and threshold-crossing bounds',
            'window_us':[start,end],
            'declared_thresholds':{'ON':packet.contrast_on,'OFF':packet.contrast_off},
            'brightness_half_code':half,
            'statistics':{'measured_pixels':int(valid.sum()),'compatible_pixels':int(agrees.sum()),
                          'contradicted_pixels':int(differs.sum()),'unknown_pixels':int((~valid).sum()),
                          'minimum_log_interval_overlap':float(slack[valid].min()) if valid.any() else None},
            'scope':'A declared threshold pair and quantized linear-brightness anchors. The start anchor defines the event reference at the window start; final subthreshold residual stays within the declared ON/OFF bounds.'}
    return report,{'main':slack,'support':valid,'selection':agrees,'uncertain':differs,
                   'predicted_log_low':predicted_low,'predicted_log_high':predicted_high,
                   'final_log_low':final_low,'final_log_high':final_high}


def opposite_changes(first,second,options):
    a=packet_from_frame(first)
    b=packet_from_frame(second)
    if a.shape!=b.shape:
        raise InputError('Event comparisons require the same original sensor grid.')
    start=max(a.start_us,b.start_us)
    end=min(a.end_us,b.end_us)
    if end<=start:
        raise InputError('The two original event records have no shared time interval.')
    a_on,a_off=count_image(a,a.select(start,end))
    b_on,b_off=count_image(b,b.select(start,end))
    first_delta=a_on*a.contrast_on-a_off*a.contrast_off
    second_delta=b_on*b.contrast_on-b_off*b.contrast_off
    valid=~a.dead&~b.dead
    if a.coverage(start,end)<end-start or b.coverage(start,end)<end-start:
        valid[:]=False
    difference=second_delta-first_delta
    return {'title':'Same-grid independent event contrast difference','window_us':[start,end],
            'statistics':{'shared_supported_pixels':int(valid.sum()),
                          'rms_log_change_difference':float(np.sqrt(np.mean(difference[valid]**2))) if valid.any() else None},
            'scope':'Direct repeated threshold-crossing contrast on the shared sensor grid. Timing, illumination and physical scene equivalence are supplied conditions.'},\
           {'main':difference,'support':valid,'first_log_increment':first_delta,'second_log_increment':second_delta}
