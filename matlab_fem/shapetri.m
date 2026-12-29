function [SF, GDSF1, GDSF2, DET] = shapetri(NPE, AL1, AL2, AL3, ELXY)
%SHAPETRI
%   SHAPETRI called in ELKMFTRI to evaluate the interpolation functions and
%   their global derivatives at the quadrature points for the linear and
%   quadratic (i.e., 3-node and 6-node) triangular elements.
persistent const_AL1 const_AL2 const_AL3 n SF3 DSF3 SF6 DSF6 GD3 GD6
if isempty(const_AL1)
    IPD = 5; NIP = 7;
    [const_AL1, const_AL2, const_AL3, ~] = quadrtri(NIP, IPD);
    AL1t = transpose(const_AL1);
    AL2t = transpose(const_AL2);
    AL3t = transpose(const_AL3);

    % Initialize the arrays.
    n = numel(const_AL1);
    SF3 = zeros(3, n);
    SF6 = zeros(6, n);
    DSF3 = zeros(3, 3, n);
    DSF6 = zeros(3, 6, n); % GDSF = zeros(2, NPE);

    % Linear Lagrane interpolation for three-node element.
    SF3(1,:) = AL1t;
    SF3(2,:) = AL2t;
    SF3(3,:) = AL3t;
    DSF3(1,1,:) = 1.0;
    DSF3(2,2,:) = 1.0;
    DSF3(3,3,:) = 1.0;
    GD3 = DSF3(1:2, :, :) - repmat(DSF3(3, :, :), 2, 1);
    
    % Quadratic Lagrange interpolation functions for six-nde element.
    SF6(1,:) = AL1t .* (2.0 .* AL1t - 1);
    SF6(2,:) = AL2t .* (2.0 .* AL2t - 1);
    SF6(3,:) = AL3t .* (2.0 .* AL3t - 1);
    SF6(4,:) = 4.0 .* AL1t .* AL2t;
    SF6(5,:) = 4.0 .* AL2t .* AL3t;
    SF6(6,:) = 4.0 .* AL3t .* AL1t;
    DSF6(1,1,:) = 4.0 .* AL1t - 1;
    DSF6(2,2,:) = 4.0 .* AL2t - 1;
    DSF6(3,3,:) = 4.0 .* AL3t - 1;
    DSF6(1,4,:) = 4.0 .* AL2t;
    DSF6(2,4,:) = 4.0 .* AL1t;
    DSF6(2,5,:) = 4.0 .* AL3t;
    DSF6(3,5,:) = 4.0 .* AL2t;
    DSF6(1,6,:) = 4.0 .* AL3t;
    DSF6(3,6,:) = 4.0 .* AL1t;
    GD6 = DSF6(1:2, :, :) - repmat(DSF6(3, :, :), 2, 1);
end

if ~isequal(AL1,const_AL1) || ~isequal(AL2,const_AL2) || ...
        ~isequal(AL3,const_AL3)
    error('Wrong input for shapetri');
end

if NPE == 3
    SF = SF3;
    GD = GD3;
elseif NPE == 6
    SF = SF6;
    GD = GD6;
else
    error('Warning !')
end

% Compute the global derivatives of SF(I). Note that the special form of
% the jacobian for area coordinates, AL3t = 1 - AL1t - AL2t is substituted.
m = size(ELXY,3);
DET = zeros(n, m);
GDSF1 = zeros(NPE, n, m);
GDSF2 = zeros(NPE, n, m);
for ii=1:m
    GDSF = zeros(2, NPE, n);
    for jj=1:n
        GD_ = GD(:, :, jj);
        GJ = GD_ * ELXY(:,:,ii);
        DET(jj, ii) = det(GJ);
        GDSF(:, :, jj) = GJ \ GD_;
    end
    GDSF = permute(GDSF,[2,3,1]);
    GDSF1(:, :, ii) = GDSF(:, :, 1);
    GDSF2(:, :, ii) = GDSF(:, :, 2);
end
% GJ = (DSF(1:2, :) - repmat(DSF(3, :), 2, 1)) * ELXY;
% DET = det(GJ);
% GJINV = inv(GJ);
% GDSF = GJINV * (DSF(1:2, :) - repmat(DSF(3, :), 2, 1));
end

