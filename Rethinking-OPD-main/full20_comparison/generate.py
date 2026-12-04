"""Use exactly the OPSD vLLM engine, grading, tokenizer, sampling seeds and request layout."""
import sys
from opsd_full20 import generation
from .common import root, checkpoint

def bind(method):
    generation.RUN=root(method)
    generation.checkpoint=lambda step: checkpoint(method,step)
    return generation

if __name__=='__main__':
    method,kind,step,rank,replicas,sha=sys.argv[1:]
    bind(method).worker(kind,int(step),int(rank),int(replicas),sha)
