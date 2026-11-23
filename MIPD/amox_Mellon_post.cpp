$PARAM @annotated
Qpop : 4.2 : Intercompartmental clearance (L/h)
Vcpop : 9 : Typical central volume of distribution (L)
Vppop : 6.4 : Peripheral volume of distribution (L)
CLpop : 14.6 : Clearance (L/h)
MIC : 1 : minimal inhibitory concentration (mg/L)
ETA1 : 0 : ETA on clearance
ETA2 : 0 : ETA on central volume
ETA3 : 0 : ETA on peripheral volume
ETA4 : 0 : ETA on inter-compartimental clearance

$CMT CENTRAL PERIPHERIQUE TOVERMIC AUC_calc

$MAIN
if(NEWIND <=1) {
  int i = 0;

  capture CL = CLpop * exp(ETA1 + ETA(1));

    while(CL > 120) {
    if(++i > 100) {
      break;
    }
    simeta();
    CL = CLpop * exp(ETA1 + ETA(1));
  }

  i = 0;

  capture Vc = Vcpop * exp(ETA2 + ETA(2));

    while(Vc < 3) {
    if(++i > 100) {
      break;
    }
    simeta();
    Vc = Vcpop * exp(ETA2 + ETA(2));
  }
}

double Vp = Vppop * exp(ETA3 + ETA(3));
double Q = Qpop * exp(ETA4 + ETA(4));
double Cmax = 0;

if(NEWIND <= 1 || EVID==1 || EVID==4) {
  Cmax = 0;   // Track Cmax in $DES
} 

$OMEGA @block
0.0729
0 0.2304
0 0 0.10891
0.143 0 0 0.3249

$SIGMA
0.0026 // proportional error
0.0008142 // additive error

$ODE
dxdt_CENTRAL = - CL / Vc * CENTRAL - Q / Vc * CENTRAL + Q / Vp * PERIPHERIQUE;
dxdt_PERIPHERIQUE = Q / Vc * CENTRAL - Q / Vp * PERIPHERIQUE;
double CP = CENTRAL/Vc;
double free_CP = 0.8*CP;
if(CP > Cmax) Cmax = CP;
double OVERMIC = 0;
if(free_CP>MIC) OVERMIC = 1;
dxdt_TOVERMIC = OVERMIC;
dxdt_AUC_calc = CENTRAL / Vc;

$TABLE
double IPRED = CENTRAL / Vc;              // Individual prediction (mg/L)
double Y = IPRED * (1 + EPS(1)) + EPS(2); // Prediction with residual error (mg/L)
capture AUC = AUC_calc;                   // Area under the curve (exposure) (mg.h/L)
double DV = Y;

$CAPTURE DV, CL, Vc, Q, Vp, Cmax, AUC