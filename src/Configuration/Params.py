"""
    This script is to assign model parameter to
    dataclass so that it can be used with the simulation
    scripts.
"""

# ====================================================
# Import package
# ====================================================

import numpy as np

from dataclasses import dataclass

# ====================================================
# dataclass for different parameters
# ====================================================

@dataclass
class Constant:
    """
        Model constants used throughout the simulation.

        Parameters:
        ---------------------
        - g : gravitational acceleration
        - R : gas constant for dry air
        - cp: specific heat at constant pressure
        - Lv: latent heat of vaporization
        - a : radius of the Earth
        - GammaT: lapse rate of temperature with height
        - T0: reference temperature at the surface
        - p0: reference pressure at the surface
    """
    g     : float = 9.81
    R     : float = 287.0
    cp    : float = 1004.0
    Lv    : float = 2.5e6
    a     : float = 6.37e6
    GammaT: float = 0.0065
    T0    : float = 300.0
    p0    : float = 1e5

@dataclass
class Dynamics:
    """
        Dynamics parameters.

        Parameters:
        ---------------------
        - c1, c2 : Phase speed
        - epsilon: dynamical damping coefficient.
    """

    c1      : float = 1.0
    c2      : float = 0.5

    epsilon : float = 0.1

@dataclass
class Moisture:
    """
        Parameters associated with the moisture budget

        Stratification factors
        ---------------------
        - a1, a2: regression coefficient of vertical moisture advection

        Interaction factors
        ---------------------
        - d1, d2: drying effect associated with convection
        - m1, m2: combining effect of convective drying and vertical moisture supply

        """

    a1: float = 1.4
    a2: float = 0.0

    d1: float = 1.1
    d2: float = -1.0

    m1: float = 0.3
    m2: float = 1.0

@dataclass
class Convection:
    """
        Parameters associated with convection parameterization

        CQE
        ---------------------
        - F     : Clausius-Clapeyron coefficient
        - b1, b2: Consumption rate of PBL MSE by convection 
        - f     : Weighting of 1st and 2nd mode in CQE
        - tau   : relaxation time scale

        Heating Configuration
        ---------------------
        - r0: ratio between upper- and lower-level heating
        - rq: relations between moisture and upper-level heating
        - g0: converted r0 in one-way system
        - gq: converted rq in one-way system 
    """

    F  : float = 4.0
    b1 : float = 1.0
    b2 : float = 2.0
    f  : float = 0.5
    tau: float = 1/12

    r0 : float = 1.0
    rq : float = 0.7

    def g0(self):
        return (1-self.r0)/(1+self.r0)

    def gq(self):
        return (2*self.rq)/(1+self.r0)

    def A(self):
        return 1 - 2*self.f + (self.b2 - self.b1) / self.F

    def B(self):
        return 1 + (self.b1 + self.b2)/self.F - self.A()*self.r0

@dataclass
class Radiation:
    """
        Parameter used for radiation parameterization
        Coefficients describe radiative heating regressed against circulation
        (alpha) or moisture (beta). RadiationOperator selects the scheme and
        applies LW/SW weights; Operator applies the overall radiation scaling.

        LW parameter
        ---------------------
        alpha11_LW, alpha21_LW: LW heating correlated with w1
        alpha12_LW, alpha22_LW: LW heating correlated with w2
        beta1_LW, beta2_LW: LW heating correlated with q

        SW parameter
        ---------------------
        alpha11_SW, alpha21_SW: SW heating correlated with w1
        alpha12_SW, alpha22_SW: SW heating correlated with w2 
        beta1_SW, beta2_SW: SW heating correlated with q

        alpha11, alpha12, alpha21, alpha22 are computed properties
        combining their corresponding LW and SW coefficients.
    """

    alpha11_LW: float = 0.0311296294376
    alpha21_LW: float = 0.0432622279458
    alpha12_LW: float = -0.0384781778056
    alpha22_LW: float = -0.0270957830764
    beta1_LW: float = 0.749693516959
    beta2_LW: float = 7.97941311279

    alpha11_SW: float = 0.00996049797523
    alpha21_SW: float = -0.024374325213
    alpha12_SW: float = -0.00216776586611
    alpha22_SW: float = 0.0264179115793
    beta1_SW: float = 1.30603505427
    beta2_SW: float = -2.40603892888

    @property
    def alpha11(self) -> float:
        return self.alpha11_LW + self.alpha11_SW

    @property
    def alpha12(self) -> float:
        return self.alpha12_LW + self.alpha12_SW

    @property
    def alpha21(self) -> float:
        return self.alpha21_LW + self.alpha21_SW

    @property
    def alpha22(self) -> float:
        return self.alpha22_LW + self.alpha22_SW

    @property
    def beta1(self) -> float:
        return self.beta1_LW + self.beta1_SW

    @property
    def beta2(self) -> float:
        return self.beta2_LW + self.beta2_SW
