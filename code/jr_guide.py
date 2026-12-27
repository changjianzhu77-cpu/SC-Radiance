"""Shared metadata and split checks."""
from pathlib import Path
import json,sys,hashlib,math,time,os
from types import SimpleNamespace
import torch
import numpy as np
ROOT=Path(__file__).resolve().parents[1]/'jr'
SCENES=('bicycle','flowers','train','grass','sculpture')
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def config(scene,kind):
    data=ROOT/'data'/scene
    outer=read(data/'split.json')
    assert len(outer['test'])==sum(map(len,outer.values()))//8
    assert len(set(sum(outer.values(),[])))==sum(len(v) for v in outer.values())
    if kind=='inner':
        split=read(ROOT/'inner_data'/scene/'split.json')
        source,query=split['train'],split['test']
        assert set(source+query)==set(outer['train'])
        run=ROOT/'disk4'/scene
    else:
        assert kind in ('test','validation')
        source,query=outer['train'],outer[kind]
        run=ROOT/'disk4'/scene
    assert set(source).isdisjoint(query) and set(source).issubset(outer['train'])
    assert set(query).isdisjoint(outer['test']) or kind=='test'
    return data,run,source,query
def paths(scene,kind):
    cache=ROOT/'guide_cache'/scene/('inner' if kind=='inner' else 'full')
    return cache,cache/(kind+'.json')
