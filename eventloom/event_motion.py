"""Known-motion event rasterization and local event-plane observations."""
import numpy as np

from .events import arrays, count_image, packet_from_frame, window
from .values import InputError, integer, value_range


def known_motion(frame,options):
    packet=packet_from_frame(frame)
    start,end,selected=window(packet,options)
    vx=value_range(options.get('velocity_x_px_per_us',.001),'Horizontal image velocity (px/µs)',-.2,.2)
    vy=value_range(options.get('velocity_y_px_per_us',0),'Vertical image velocity (px/µs)',-.2,.2)
    reference=value_range(options.get('reference_us',(start+end)/2),'Reference microsecond',start,end)
    polarity=integer(options.get('event_polarity',0),'Selected polarity (-1,0,+1)',-1,1)
    if polarity:
        selected=selected[selected[:,3]==polarity]
    x=selected[:,1]-vx*(selected[:,0]-reference)
    y=selected[:,2]-vy*(selected[:,0]-reference)
    inside=(x>=0)&(x<=packet.width-1)&(y>=0)&(y<=packet.height-1)
    x=x[inside]
    y=y[inside]
    signs=selected[inside,3]
    left=np.floor(x).astype(int)
    top=np.floor(y).astype(int)
    dx=x-left
    dy=y-top
    positive=np.zeros(packet.shape)
    negative=np.zeros(packet.shape)
    mass=np.zeros(packet.shape)
    for ox,oy,weights in [(0,0,(1-dx)*(1-dy)),(1,0,dx*(1-dy)),(0,1,(1-dx)*dy),(1,1,dx*dy)]:
        xx=left+ox
        yy=top+oy
        valid=(xx<packet.width)&(yy<packet.height)
        np.add.at(positive,(yy[valid],xx[valid]),weights[valid]*(signs[valid]>0))
        np.add.at(negative,(yy[valid],xx[valid]),weights[valid]*(signs[valid]<0))
        np.add.at(mass,(yy[valid],xx[valid]),weights[valid])
    signed=positive-negative
    supported=(mass>0)&~packet.dead
    if packet.coverage(start,end)<end-start:
        supported[:]=False
    squared=float(np.mean(signed[supported]**2)) if supported.any() else None
    report={'title':'Known-motion compensated event image','window_us':[start,end],
            'velocity_px_per_us':[vx,vy],'reference_us':reference,
            'statistics':{'selected_events':len(selected),'inside_warp_events':int(inside.sum()),
                          'clipped_warp_events':int((~inside).sum()),'deposited_mass':float(mass.sum()),
                          'supported_output_pixels':int(supported.sum()),'mean_squared_signed_accumulation':squared},
            'scope':'A declared constant image-plane translation and bilinear event deposition. This operation does not estimate a scene velocity or resolve competing motions.'}
    return report,{'main':signed,'support':supported,'positive_mass':positive,'negative_mass':negative,'event_mass':mass}


def local_plane(frame,options):
    packet=packet_from_frame(frame)
    start,end,selected=window(packet,options)
    x=integer(options.get('pixel_x',70),'Local plane source x',0,packet.width-1)
    y=integer(options.get('pixel_y',55),'Local plane source y',0,packet.height-1)
    radius=integer(options.get('plane_radius_px',5),'Local event-plane radius',1,30)
    polarity=integer(options.get('plane_polarity',1),'Plane polarity',-1,1)
    records=selected[(abs(selected[:,1]-x)<=radius)&(abs(selected[:,2]-y)<=radius)]
    if polarity:
        records=records[records[:,3]==polarity]
    marker=np.zeros(packet.shape,dtype=bool)
    marker[max(0,y-radius):min(packet.height,y+radius+1),max(0,x-radius):min(packet.width,x+radius+1)]=True
    if len(records)<3:
        raise InputError('This source window needs at least three measured events for a plane observation.')
    matrix=np.column_stack([records[:,1]-x,records[:,2]-y,np.ones(len(records))])
    baseline=int(records[0,0])
    target=records[:,0]-baseline
    coefficients,_,rank,singular=np.linalg.lstsq(matrix,target,rcond=None)
    error=target-matrix@coefficients
    gradient=coefficients[:2]
    norm=float(np.dot(gradient,gradient))
    normal_velocity=(gradient/norm).tolist() if rank==3 and norm>1e-12 else None
    on,off=count_image(packet,records)
    return {'title':'Local measured event-time plane','window_us':[start,end],
            'source_centre':[x,y],'time_origin_us':baseline,
            'plane_t_minus_origin_us':{'per_x_pixel':float(coefficients[0]),'per_y_pixel':float(coefficients[1]),'intercept':float(coefficients[2])},
            'statistics':{'events':len(records),'fit_rank':int(rank),'rms_time_error_us':float(np.sqrt(np.mean(error**2))),
                          'normal_image_velocity_px_per_us':normal_velocity},
            'scope':'Least-squares plane on original event times. A normal velocity is not a full two-dimensional object motion; rank deficiency remains explicit.'},\
           arrays(packet,on-off,{'selection':marker&~packet.dead},complete=False)


def time_bins(frame,options):
    packet=packet_from_frame(frame)
    start,end,selected=window(packet,options)
    count=integer(options.get('time_bins',20),'Timeline bin count',2,200)
    edges=np.linspace(start,end,count+1)
    on=np.histogram(selected[selected[:,3]>0,0],bins=edges)[0]
    off=np.histogram(selected[selected[:,3]<0,0],bins=edges)[0]
    rows=[]
    for i in range(count):
        a,b=float(edges[i]),float(edges[i+1])
        observed=packet.coverage(a,b)
        rows.append({'start_us':a,'end_us':b,'ON_events':int(on[i]),'OFF_events':int(off[i]),
                     'observed_microseconds':observed,
                     'event_rate_per_second':float((on[i]+off[i])*1e6/observed) if observed else None})
    positive,negative=count_image(packet,selected)
    return {'title':'Recorded event-time histogram','bins':rows,
            'statistics':{'bins':count,'selected_events':len(selected),'observed_duration_us':packet.coverage(start,end)}},\
           arrays(packet,positive+negative,complete=False)
