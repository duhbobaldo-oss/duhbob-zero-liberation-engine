"""Extract the state and two independent intensity inputs of one system."""

import math


def read_intensity(row, column):
    value = row.get(column)
    if value is None or (isinstance(value, str) and not value.strip()):
        return 0.0
    intensity = float(value)
    if math.isnan(intensity):
        return 0.0
    return min(1.0, max(0.0, intensity))


class SystemAdapter:
    def __init__(self, name, fields, hazard_col="hazard_intensity",
                 intervention_col="intervention_intensity"):
        self.name = name
        if isinstance(fields, str):
            raise ValueError("Fields must be a sequence of column names.")
        self.fields = tuple(fields)
        if not 1 <= len(self.fields) <= 4:
            raise ValueError("A system must have between 1 and 4 state fields.")
        columns = (*self.fields, hazard_col, intervention_col)
        if any(not isinstance(column, str) or not column.strip() for column in columns):
            raise ValueError("State and intensity column names must be nonempty strings.")
        if len(set(columns)) != len(columns):
            raise ValueError("State and intensity columns must be distinct.")
        self.hazard_col = hazard_col
        self.intervention_col = intervention_col

    def state(self, row):
        values = tuple(float(row[field]) for field in self.fields)
        if not all(math.isfinite(value) for value in values):
            raise ValueError(f"{self.name}: state values must be finite.")
        return values

    def controls(self, row):
        return read_intensity(row, self.hazard_col), read_intensity(row, self.intervention_col)

    def read_row(self, row):
        """Return this system's state and (hazard, intervention) in that order."""
        return self.state(row), self.controls(row)
