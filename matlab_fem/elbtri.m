function ELB = elbtri(NPE1D, ELX)
%ELBTRI
%   ELBTRI computes the boundary matrices.
%
%       X           Global (i.e., problme) coordinate
%       XI          Local (i.e., element) coordinate
%       H           Element length
%       SF          Interpolation (or shape) functions
%       DSF         First derivative of SF with respect to XI
%       DDSF        Second derivative of SF w.r.t. XI
%       GDSF        First derivative of SF w.r.t. X
%       GDDSF       Second derivative of SF w.r.t. X
%       GJ          Jacobian of the transformation
%       NGP         Number of Gauss points
%       GAUSPT      Matrix of Gauss points: N-th column corresponds to the
%                   N-point Gauss rule
%       GAUSWT      Matrix of Gauss weights (see the comment above)

persistent GAUSPT GAUSWT

if isempty(GAUSPT)
    % Gauss points.
    GAUSPT = [0.0  -0.57735027  -0.77459667  -0.86113631  -0.90617975;
              0.0   0.57735027   0.0         -0.33998104  -0.53846931;
              0.0   0.0          0.77459667   0.33998104   0.0       ;
              0.0   0.0          0.0          0.86113631   0.53846931;
              0.0   0.0          0.0          0.0          0.90617975];

    % Gauss weights.
    GAUSWT = [2.0   1.0          0.55555555   0.34785485   0.23692689;
              0.0   1.0          0.88888889   0.65214515   0.47862867;
              0.0   0.0          0.55555555   0.65214515   0.56888889;
              0.0   0.0          0.0          0.34785485   0.47862867;
              0.0   0.0          0.0          0.0          0.23692689];
end

% Element length.
H = ELX(NPE1D) - ELX(1);

% Number of Gauss points.
if NPE1D >= 2 && NPE1D <= 4
    NGP = NPE1D;
else
    error('Warning !')
end

% Initialize the arrays.
ELB = zeros(NPE1D);

XI = GAUSPT(1:NGP, NGP);
[SF, ~, ~, GJ] = shape1d(H, NPE1D, XI);
CONST = GJ * GAUSWT(1:NGP, NGP);
for NI = 1:NGP
    ELB = ELB + SF(:,NI) * SF(:,NI).' * CONST(NI);

% % For-loop on number of Gauss points.
% for NI = 1:NGP
%     XI = GAUSPT(NI, NGP);
%     [SF, ~, ~, GJ] = shape1d(H, NPE1D, XI);
%     CONST = GJ * GAUSWT(NI, NGP);
%     
%     ELB = ELB + SF * SF.' * CONST;
end
end


