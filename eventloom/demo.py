"""Explicitly synthetic threshold events from a known log-intensity image movie."""
from datetime import datetime,timezone
from io import BytesIO
import json

import numpy as np
from PIL import Image

from .frame import from_upload
from .events import SCHEMA

TRAINING_SOURCE='Synthetic asynchronous contrast sensor, moving log-light shapes'
TRAINING_LABEL='E-01 · Synthetic event images'
WIDTH=160
HEIGHT=104
CONTRAST=.2
END=24000


def log_scene(t):
    yy,xx=np.mgrid[:HEIGHT,:WIDTH]
    centre=35+.0016*t
    blob=1.7*np.exp(-((xx-centre)**2/170+(yy-43)**2/310))
    slant=1.1*np.exp(-((xx-(105-.0009*t)-.32*(yy-62))**2/60+(yy-64)**2/420))
    fixed=.32*np.exp(-((xx-129)**2+(yy-20)**2)/180)
    return np.log(30)+blob+slant+fixed


def png(values):
    image=Image.fromarray(np.uint8(np.clip(np.rint(values),0,255)))
    stream=BytesIO()
    image.save(stream,format='PNG')
    return stream.getvalue()


def raw_events():
    reference=log_scene(0).copy()
    records=[]
    for t in range(400,END,400):
        target=log_scene(t)
        delta=target-reference
        on=np.maximum(0,np.floor(delta/CONTRAST)).astype(int)
        off=np.maximum(0,np.floor(-delta/CONTRAST)).astype(int)
        for sign,counts in [(1,on),(-1,off)]:
            yy,xx=np.nonzero(counts)
            for y,x in zip(yy,xx):
                records.extend([[t,int(x),int(y),sign] for _ in range(int(counts[y,x]))])
        reference+=(on-off)*CONTRAST
    records.sort(key=lambda row:row[0])
    return {'schema':SCHEMA,'width':WIDTH,'height':HEIGHT,'start_us':0,'end_us':END,
            'contrast_on':CONTRAST,'contrast_off':CONTRAST,'sensor':'Synthetic E-01 discrete contrast camera',
            'synthetic':True,'missing_intervals_us':[],'dead_pixels':[], 'events':records,
            'notes':'Synthetic threshold crossings of a procedural log-light scene sampled every 400 µs. Repeated events at a time retain separate crossings.'}


def survey_frames():
    raw=raw_events()
    shared={'captured_at':datetime(2026,12,2,tzinfo=timezone.utc).isoformat(),
            'mm_per_pixel':.1,'orientation':'upright','light_mode':'unrecorded',
            'instrument':'Synthetic contrast camera','specimen_kind':'event_stream','specimen_part':'initial',
            'notes':'Synthetic event movie; source JSON retains original microseconds, sensor pixels and polarity.'}
    first=from_upload(json.dumps(raw,separators=(',',':')).encode(),shared|{'name':'E-01 · Original asynchronous events'},
                      source_name='SYNTHETIC-E01-events.evjson',synthetic=True)
    initial=np.exp(log_scene(0))
    final=np.exp(log_scene(END-400))
    reference=from_upload(png(initial),shared|{'name':'E-01 · Brightness anchor at 0 µs','specimen_kind':'brightness_anchor'},
                          source_name='SYNTHETIC-E01-anchor.png',synthetic=True)
    finish=from_upload(png(final),shared|{'name':'E-01 · Independent final brightness image','specimen_kind':'brightness_anchor','specimen_part':'final'},
                       source_name='SYNTHETIC-E01-final.png',synthetic=True)
    incomplete=raw|{'missing_intervals_us':[[8800,10400]],
                    'events':[row for row in raw['events'] if not 8800<=row[0]<10400]}
    missing=from_upload(json.dumps(incomplete,separators=(',',':')).encode(),shared|{'name':'E-01 · Event packet with missing time'},
                        source_name='SYNTHETIC-E01-missing.evjson',synthetic=True)
    return [first,reference,finish,missing]
