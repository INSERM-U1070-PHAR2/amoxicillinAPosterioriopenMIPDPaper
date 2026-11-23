$PARAM @annotated
TVKe: 1.69: elimination constant (/h)
TVVc: 5.70 : Typical central volume (L)
TVK12: 0.247 : Typical central to peripheral constant
TVK21: 11.43 : Typical peripheral to central constant
TVCCRCL: 0.946 : Typical effect of GFR on ke
ETA1 : 0 : ETA on elimination constant
ETA2 : 0 : ETA on volume
ETA3 : 0 : ETA on k12
ETA4 : 0 : ETA on k21
ETA5 : 0 : ETA on GFR effect on ke

$PARAM @annotated @covariates
CREAT : 1 : sérum creatinine en mg/dL
MIC: 1 : CMI value for PK/PD index
SEX : 0 : male
AGE : 60 : in years
BSA : 1.73 : body surface area in m2
WT : 72 : body weight in kg

$CMT @annotated
CENTRAL  : Central compartment (mg/L)[ADM, OBS]
PERIPHERIQUE : Peripheral compartment (mg)
TOVERMIC : Time above minimal inhibitory concentration
AUC_calc : Area under the curve

$MAIN

double A, B;
double sex_factor;

if(SEX == 1) {
  if(CREAT <= 0.7) {
    A = 0.7;
    B = -0.241;
  } else {
    A = 0.7;
    B = -1.2;
  }
  sex_factor = 1.012;
} else {
  if(CREAT <= 0.9) {
    A = 0.9;
    B = -0.302;
  } else {
    A = 0.9;
    B = -1.2;
  }
  sex_factor = 1.0;
}

double CRCL = 142 * pow(CREAT / A, B) * pow(0.9938, AGE) * sex_factor;
double CCRCL = TVCCRCL * exp(ETA5 + ETA(5));
double K10 = TVKe * pow(CRCL / 64.92, CCRCL) * exp(ETA1 + ETA(1));
double Vc = TVVc * exp(ETA2 + ETA(2));
double K12 = TVK12 * exp(ETA3 + ETA(3));
double K21 = TVK21 * exp(ETA4 + ETA(4));
double Cmax = 0;

if(NEWIND <= 1 || EVID==1 || EVID==4) {
  Cmax = 0;   // Track Cmax in $DES
}

$OMEGA
0.0367
0.061
1.11
0.194
0.096

$SIGMA
0.0026 // proportional error
0.0008142 // additive error

$ODE
dxdt_CENTRAL   =  K21 * PERIPHERIQUE - (K10 + K12) * CENTRAL;
dxdt_PERIPHERIQUE =  K12 * CENTRAL - K21 * PERIPHERIQUE;
double CP = CENTRAL/Vc;
double free_CP = 0.8*CP;
if(CP > Cmax) Cmax = CP;
double OVERMIC = 0;
if(free_CP>MIC) OVERMIC = 1;
dxdt_TOVERMIC = OVERMIC;
dxdt_AUC_calc = CP;

$TABLE
double IPRED = CP;                        // Individual prediction (mg/L)
double Y = CP * (1 + EPS(1)) + EPS(2);    // Prediction with residual error (mg/L)
capture CL = K10 * Vc;
capture AUC = AUC_calc;
capture DV = Y;
capture Q = K12 * Vc;
capture Vp = Q / K21;

$CAPTURE DV CL Vc Q Vp Cmax AUC