function [SF, GDSF, GDDSF, GJ] = shape1d(H, NPE1D, XI)
%SHAPE1D
%   Called in ELBTRI to compute shape functions and their derivatives for
%   Lagrange linear, quadratic and cubic elements.
%
%       X       Global (i.e., problme) coordinate
%       XIt      Local (i.e., element) coordinate
%       H       Element length
%       SF      Interpolation (or shape) functions
%       DSF     First derivative of SF with respect to XIt
%       DDSF    Second derivative of SF w.r.t. XIt
%       GDSF    First derivative of SF w.r.t. X
%       GDDSF   Second derivative of SF w.r.t. X
%       GJ      Jacobian of the transformation

% Initialize the arrays.
n = numel(XI);
SF = zeros(NPE1D, n);
DSF = zeros(NPE1D, n);
DDSF = zeros(NPE1D, n);
XIt = transpose(XI);

% Lagrange interpolation function used for linear, quadratic and cubic
% approximation of second-order equations.

% Linear interpolation functions.
if NPE1D == 2
    SF(1,:) = 0.5 * (1.0 - XIt);
    SF(2,:) = 0.5 * (1.0 + XIt);
    DSF(1,:) = -0.5;
    DSF(2,:) = 0.5;
    DDSF(1,:)= 0.0;
    DDSF(2,:)= 0.0;
elseif NPE1D == 3 % Quadratic interpolation functions.
    SF(1,:) = -0.5 * XIt *( 1.0 - XIt);
    SF(2,:) = 1.0 - XIt * XIt;
    SF(3,:) = 0.5 * XIt * (1.0 + XIt);
    DSF(1,:) = -0.5 * (1.0 - 2.0 * XIt);
    DSF(2,:) = -2.0 * XIt;
    DSF(3,:) = 0.5 * (1.0 + 2.0 * XIt);
    DDSF(1,:)= 1.0;
    DDSF(2,:)= -2.0;
    DDSF(3,:)= 1.0;
elseif NPE1D == 4 % Cubic interpolation functions.
    SF(1,:) = 0.0625 * (1.0 - XIt) * (9.0 * XIt * XIt - 1.0);
    SF(2,:) = 0.5625 * (1.0 - XIt * XIt) * (1.0 - 3.0 * XIt);
    SF(3,:) = 0.5625 * (1.0 - XIt * XIt) * (1.0 + 3.0 * XIt);
    SF(4,:) = 0.0625 * (9.0 * XIt * XIt - 1.0) * (1.0 + XIt);
    DSF(1,:) = 0.0625 * (1.0 + 18.0 * XIt - 27.0 * XIt * XIt);
    DSF(2,:) = 0.5625 * (-3.0 - 2.0 * XIt + 9.0 * XIt * XIt);
    DSF(3,:) = 0.5625 * (3.0 - 2.0 * XIt - 9.0 * XIt * XIt);
    DSF(4,:) = 0.0625 * (18.0 * XIt + 27.0 * XIt * XIt - 1.0);
    DDSF(1,:)= 0.0625 * (18.0 - 54.0 * XIt);
    DDSF(2,:)= 0.5625 * (-2.0 + 18.0 * XIt);
    DDSF(3,:)= 0.5625 * (-2.0 - 18.0 * XIt);
    DDSF(4,:)= 0.0625 * (18.0 + 54.0 * XIt);
else
    error('Warning !')
end

% Compute derivatives of the interpolation functions w.r.t. X.
GJ = H * 0.5;
GDSF = DSF / GJ;
GDDSF = DDSF / GJ;


