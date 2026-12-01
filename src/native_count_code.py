"""Encode native availability counts without changing the fixed channel budget."""

from operator import index

import numpy as np


def native_count_labels(channels, leads):
    channels,leads=index(channels),index(leads)
    if channels < 3 or leads < 1:
        raise ValueError("At least three channels per group and one lead are required.")
    return 2*(channels-1)*leads + 1


def encode_count(count, channels=3, leads=3):
    count=np.asarray(count)
    if not np.issubdtype(count.dtype,np.integer) or np.any((count<0)|(count>2*channels*leads)):
        raise ValueError("Availability counts must be integers within the scheduled grid.")
    return count % native_count_labels(channels,leads)


def decode_count(label, flags, channels=3, leads=3):
    flags=np.asarray(flags)
    label=np.asarray(label)
    modulus=native_count_labels(channels,leads)
    if flags.dtype!=np.bool_ or flags.ndim==0 or flags.shape[-1]!=2*leads:
        raise ValueError("A flag is required for each scheduled coordinate in both selected channels.")
    if not np.issubdtype(label.dtype,np.integer) or np.any((label<0)|(label>=modulus)):
        raise ValueError("The encoded count label is outside its alphabet.")
    local=flags.sum(axis=-1)
    count=local + (label-local) % modulus
    if np.any(count>2*channels*leads):
        raise ValueError("The encoded count is incompatible with the available local flags.")
    return count
