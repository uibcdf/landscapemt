"""Store and recover physical arrays in the BenchLab NPZ files."""

import json

import numpy as np
import pyunitwizard as puw


def put(arrays, key, values, units):
    record = puw.QuantityRecord.from_quantity(puw.quantity(values, units), field=key)
    arrays[key] = record.values
    arrays[key + "_metadata"] = json.dumps(record.to_metadata())


def read_values(archive, field, unit):
    # Before serialization the same metadata is a string, after NPZ loading a scalar array.
    metadata = json.loads(np.asarray(archive[field + "_metadata"]).item())
    record = puw.QuantityRecord.from_array(archive[field], metadata=metadata)
    values = puw.get_value(record.to_quantity(field=field, unit=unit), to_unit=unit)
    if not np.isfinite(values).all():
        raise ValueError(f"Nonfinite {field}")
    return values
