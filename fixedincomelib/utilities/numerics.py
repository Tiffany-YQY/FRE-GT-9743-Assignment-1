import copy
import numpy as np
from abc import ABC, abstractmethod
from enum import Enum
from typing import List, Optional

class InterpMethod(Enum):

    PIECEWISE_CONSTANT_LEFT_CONTINUOUS = 'PIECEWISE_CONSTANT_LEFT_CONTINUOUS'
    LINEAR = 'LINEAR'

    @classmethod
    def from_string(cls, value: str) -> 'InterpMethod':
        if not isinstance(value, str):
            raise TypeError("value must be a string")
        try:
            return cls(value.upper())
        except ValueError:
            raise ValueError(f"Invalid token: {value}")

    def to_string(self) -> str:
        return self.value

class ExtrapMethod(Enum):
    
    FLAT = 'FLAT'
    LINEAR = 'LINEAR'

    @classmethod
    def from_string(cls, value: str) -> 'ExtrapMethod':
        if not isinstance(value, str):
            raise TypeError("value must be a string")
        try:
            return cls(value.upper())
        except ValueError:
            raise ValueError(f"Invalid token: {value}")

    def to_string(self) -> str:
        return self.value

class Interpolator1D(ABC):

    def __init__(self,
                 axis1 : np.ndarray, 
                 values : np.ndarray, 
                 interpolation_method : InterpMethod,
                 extrpolation_method : ExtrapMethod) -> None:

        self.axis1_ = axis1
        self.values_ = values
        self.interp_method_ = interpolation_method
        self.extrap_method_ = extrpolation_method
        self.length_ = len(self.axis1)

    @abstractmethod
    def interpolate(self, x : float) -> float:
        pass

    @abstractmethod
    def integrate(self, start_x : float, end_x : float):
        pass

    @abstractmethod
    def gradient_wrt_ordinate(self, x : float):
        pass

    @abstractmethod
    def gradient_of_integrated_value_wrt_ordinate(self, start_x : float, end_x : float):
        pass
    
    @property
    def axis1(self) -> np.ndarray:
        return self.axis1_
    
    @property
    def values(self) -> np.ndarray:
        return self.values_
    
    @property
    def length(self) -> int:
        return self.length_

    @property
    def interp_method(self) -> str:
        return self.interp_method_.to_string()
    
    @property
    def extrap_method(self) -> str:
        return self.extrap_method_.to_string()

class Interpolator1DPCP(Interpolator1D):

    def __init__(self, axis1: np.ndarray, values: np.ndarray, extrpolation_method: ExtrapMethod) -> None:
        super().__init__(axis1, values, InterpMethod.PIECEWISE_CONSTANT_LEFT_CONTINUOUS, extrpolation_method)
        assert self.extrap_method_ == ExtrapMethod.FLAT

    def interpolate(self, x: float) -> float:
        # flat left extrapolation
        if x < self.axis1[0]:
            return float(self.values[0])

        # flat right extrapolation
        if x >= self.axis1[-1]:
            return float(self.values[-1])

        # left-continuous buckets: find first knot >= x, return that ordinate
        for i in range(len(self.axis1) - 1):
            if x >= self.axis1[i] and x < self.axis1[i+1]:
                return float(self.values[i+1])
        
        return float(self.values[-1])
    
    def gradient_wrt_ordinate(self, x : float):
        grad = np.zeros(self.length, dtype=float)

        if x < self.axis1[0]:
            grad[0] = 1.0
            return grad

        if x >= self.axis1[-1]:
            grad[-1] = 1.0
            return grad

        for i in range(len(self.axis1) - 1):
            if x >= self.axis1[i] and x < self.axis1[i+1]:
                grad[i+1] = 1.0
                return grad

        grad[-1] = 1.0
        return grad

    def integrate(self, start_x : float, end_x : float):
        if start_x == end_x:
            return 0.0

        sign = 1.0
        a = float(start_x)
        b = float(end_x)
        if a > b:
            a, b = b, a
            sign = -1.0

        # If only one knot, function is flat everywhere at y0 under this convention
        if self.length == 1:
            return sign * (b - a) * float(self.values[0])

        acc = 0.0

        # intervals i = 0..N:
        # i=0: (-inf, x0] uses y0
        # i=1..N-1: (x_{i-1}, x_i] uses y_i
        # i=N: (x_{N-1}, inf) uses y_{N-1}
        for i in range(self.length + 1):
            if i == 0:
                interval_s = -np.inf
                interval_e = self.axis1[0]
                idx = 0
            elif i == self.length:
                interval_s = self.axis1[-1]
                interval_e = np.inf
                idx = self.length - 1
            else:
                interval_s = self.axis1[i - 1]
                interval_e = self.axis1[i]
                idx = i

            seg_s = a if interval_s == -np.inf else max(a, interval_s)
            seg_e = b if interval_e == np.inf else min(b, interval_e)

            if seg_e > seg_s:
                acc += (seg_e - seg_s) * float(self.values[idx])

            # once we passed the upper bound, we can stop
            if interval_e >= b:
                break

        return sign * acc

    def gradient_of_integrated_value_wrt_ordinate(self, start_x : float, end_x : float):
        grad = np.zeros(self.length, dtype=float)

        if start_x == end_x:
            return grad

        sign = 1.0
        a = float(start_x)
        b = float(end_x)
        if a > b:
            a, b = b, a
            sign = -1.0

        if self.length == 1:
            grad[0] = (b - a)
            return sign * grad

        for i in range(self.length + 1):
            if i == 0:
                interval_s = -np.inf
                interval_e = self.axis1[0]
                idx = 0
            elif i == self.length:
                interval_s = self.axis1[-1]
                interval_e = np.inf
                idx = self.length - 1
            else:
                interval_s = self.axis1[i - 1]
                interval_e = self.axis1[i]
                idx = i

            seg_s = a if interval_s == -np.inf else max(a, interval_s)
            seg_e = b if interval_e == np.inf else min(b, interval_e)

            if seg_e > seg_s:
                grad[idx] += (seg_e - seg_s)

            if interval_e >= b:
                break

        return sign * grad

class InterpolatorFactory:

    @staticmethod
    def create_1d_interpolator(axis1 : np.ndarray | List, 
                               values : np.ndarray | List, 
                               interpolation_method : InterpMethod,
                               extrpolation_method : ExtrapMethod):


        axis1_ = copy.deepcopy(axis1)
        values_ = copy.deepcopy(values)
        if isinstance(axis1_, list):
            axis1_ = np.array(axis1_)
        if isinstance(values_, list):
            values_ = np.array(values_)
        assert len(axis1_.shape) == 1 and len(values_.shape) == 1
        assert len(axis1_) == len(values_)
        assert np.all(np.diff(axis1_) >= 0)
    
        if interpolation_method == InterpMethod.PIECEWISE_CONSTANT_LEFT_CONTINUOUS:
            return Interpolator1DPCP(axis1_, values_, extrpolation_method)
        else:
            raise Exception('Currently only support PCP interpolation')
