"""Ordinary event-camera originals, image measurements, exports and source replay."""
from hashlib import sha256
from io import BytesIO
from zipfile import ZipFile
import json


def verify(call):
    def request(method,route,body=None,binary=False):
        status,raw=call(method,route,body)
        assert status<400,(method,route,status,raw[:250])
        return raw if binary else json.loads(raw)
    ws=request('POST','/api/workspaces/demo',{})
    root='/api/workspaces/'+ws['id']
    captures=request('GET',root)['captures']
    def source(label):return next(c['id'] for c in captures if c['measurement']['name'].endswith(label))
    packet=source('Original asynchronous events')
    initial=source('Brightness anchor at 0 µs')
    final=source('Independent final brightness image')
    missing=source('Event packet with missing time')
    checks={}
    saved={}
    operations=['event-ledger','event-image','polarity-balance','time-surface','activity-rate','log-increment',
                'anchored-image','source-timeline','refractory-selection','neighbour-support','motion-image',
                'local-plane','time-bins','event-tensor','spatial-window','anchor-bounds','contrast-repeat',
                'contrast-path','active-interval']
    for op in operations:
        sources=[packet]
        if op=='anchored-image':sources.append(initial)
        if op=='anchor-bounds':sources.extend([initial,final])
        if op=='contrast-repeat':sources.append(missing)
        result=request('POST',root+'/measure',{'operation':op,'captures':sources,'params':{},
                                               'save':op in ['event-image','anchored-image','motion-image','anchor-bounds']})
        checks[op]=result['report'].get('statistics',{})
        if result.get('id'):
            saved[op]=result['id']
            assert request('POST','/api/results/'+result['id']+'/reproduce',{})['match']
    assert checks['event-ledger']['ON_events']==11452
    assert checks['event-ledger']['OFF_events']==9957
    assert checks['anchor-bounds']['contradicted_pixels']==0
    assert checks['contrast-repeat']['shared_supported_pixels']==0
    base='/api/results/'+saved['event-image']
    window=request('GET',base+'/event-window.evjson',binary=True)
    event_json=json.loads(window)
    assert len(event_json['events'])==21409
    tensor=request('GET',base+'/event-tensor.npz',binary=True)
    assert set(ZipFile(BytesIO(tensor)).namelist())=={'positive_count.npy','negative_count.npy','support.npy','time_edges_us.npy','contrast_on.npy','contrast_off.npy','original_sha256.npy'}
    rows=request('GET',base+'/events.csv',binary=True)
    assert len(rows.splitlines())==21410
    movie=request('GET',base+'/event-movie.gif',binary=True)
    assert movie.startswith(b'GIF')
    original=request('GET','/api/captures/'+packet+'/original',binary=True)
    assert json.loads(original)['schema']=='eventloom-events-v1'
    return {'workspace':ws['id'],'sources':{'events':packet,'initial':initial,'final':final,'missing':missing},
            'checks':checks,'saved':saved,'original_sha256':sha256(original).hexdigest(),
            'window_sha256':sha256(window).hexdigest(),'tensor_sha256':sha256(tensor).hexdigest(),
            'movie_sha256':sha256(movie).hexdigest()}


if __name__=='__main__':
    from urllib.request import Request,urlopen
    from urllib.error import HTTPError
    import sys
    url=sys.argv[1] if len(sys.argv)>1 else 'http://127.0.0.1:20638'
    def call(method,path,body=None):
        data=json.dumps(body).encode() if body is not None else None
        req=Request(url+path,data=data,method=method,headers={'Content-Type':'application/json'})
        try:
            with urlopen(req,timeout=45) as response:return response.status,response.read()
        except HTTPError as response:return response.code,response.read()
    print(json.dumps(verify(call),indent=2))
