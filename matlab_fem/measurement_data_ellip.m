function [PHI_obtained, GLMUA, GLMUSP] = measurement_data_ellip(mu_a, mu_sp, ...
    contrast_mu_a, contrast_mu_sp, r_c, o_c, o_theta, NOD, GLXY_base, ...
    GLXY_inv_base, n_source, f, d_mm, ar, varargin)
% Clean, physics-consistent elliptical FEM forward solver.
% Scales BOTH forward and inverse meshes BEFORE computing ELXY, boundary
% conditions, source/detector snapping, and element stiffness matrices.
% Major axis along x: a = d_mm / 2; minor axis along y: b = a / ar.

persistent ALPHA C S0 IELTYP NPE NPE1D IPD NIP
if isempty(ALPHA)
    ALPHA = 0.177;
    C = 2.04E11;
    S0 = 1;
    IELTYP = 1;
    NPE = 3;
    NPE1D = 2;
    IPD = 5;
    NIP = 7;
end

n_detector = n_source;
percent_noise = 0;
optical_noise = 0;
additive_noise = Inf;

parser = inputParser;
addParameter(parser, 'n_detector', n_detector);
addParameter(parser, 'percent_noise', percent_noise);
addParameter(parser, 'optical_noise', optical_noise);
addParameter(parser, 'additive_noise', additive_noise);
parse(parser, varargin{:});
n_detector     = parser.Results.n_detector;
percent_noise  = parser.Results.percent_noise;
optical_noise  = parser.Results.optical_noise;
additive_noise = parser.Results.additive_noise;

OMEGA = 2 * pi * f;
o_theta = o_theta / 180.0 * pi;
d_ref = 80.0;
scale_x = d_mm / d_ref;
scale_y = (d_mm / d_ref) / ar;
a_axis = d_mm / 2.0;
b_axis = a_axis / ar;

% Scale both meshes cleanly BEFORE element assembly
GLXY = [GLXY_base(:,1) * scale_x, GLXY_base(:,2) * scale_y];
GLXY_inverse = [GLXY_inv_base(:,1) * scale_x, GLXY_inv_base(:,2) * scale_y];

NEM = size(NOD, 1);
NNM = size(GLXY, 1);

GLX = GLXY(:,1);
GLY = GLXY(:,2);
ELX = zeros(NPE, NEM);
ELY = zeros(NPE, NEM);
for e = 1:NEM
    ELX(:,e) = GLX(NOD(e,:));
    ELY(:,e) = GLY(NOD(e,:));
end
ELXY = ELX;
ELXY(:,:,2) = ELY;
ELXY = permute(ELXY, [1, 3, 2]);

% True elliptical boundary nodes
BflagFEM = zeros(NNM, 1);
k_bnd = boundary(GLXY(:,1), GLXY(:,2), 0);
BflagFEM(k_bnd) = 1;
BflagFEM = logical(BflagFEM);

% Snap sources onto true elliptical perimeter (a*cos(th), b*sin(th))
thetaSource = linspace(0, 2*pi - 2*pi/n_source, n_source)';
SX = a_axis * cos(thetaSource);
SY = b_axis * sin(thetaSource);
DT = delaunayTriangulation(GLXY(:,1), GLXY(:,2));
SIND = nearestNeighbor(DT, SX, SY);

% Assign optical properties (circular inclusions in physical mm)
base_s = gendmuamap(GLXY, contrast_mu_sp, r_c, o_c, o_theta);
GLMUSP = mu_sp * base_s;
base_a = gendmuamap(GLXY, contrast_mu_a, r_c, o_c, o_theta);
GLMUA = mu_a * base_a;

if optical_noise > 0
    ns_r = rand(size(GLMUSP)) - 0.5;
    GLMUSP = GLMUSP + optical_noise * std(GLMUSP(:)) / 100.0 .* ns_r;
    na_r = rand(size(GLMUA)) - 0.5;
    GLMUA = GLMUA + optical_noise * std(GLMUA(:)) / 100.0 .* na_r;
end
GLD = 1.0 ./ (3.0 * (GLMUA + GLMUSP));

ELMUA = zeros(NPE, NEM);
ELD = zeros(NPE, NEM);
for e = 1:NEM
    ELMUA(:,e) = GLMUA(NOD(e,:));
    ELD(:,e)   = GLD(NOD(e,:));
end

% Assemble global system matrix and source vectors
GLK = sparse(NNM, NNM);
GLF = zeros(NNM, n_source);
[flag, pos] = ismember(NOD, SIND);
for e = 1:NEM
    tmp_flag = flag(e,:);
    if any(tmp_flag)
        tmp_NOD = NOD(e,:);
        tmp_pos = nonzeros(pos(e,:));
        s_term = -S0 * diag(tmp_flag);
        GLF(tmp_NOD, tmp_pos) = GLF(tmp_NOD, tmp_pos) + s_term(:, tmp_flag);
    end
end

ELK = elktri(NPE, NIP, IPD, ELXY, ELD, ELMUA, OMEGA, C);
for e = 1:NEM
    tmp_NOD = NOD(e,:);
    [idx, idy] = meshgrid(tmp_NOD);
    GLK = GLK + sparse(idy, idx, ELK(:,:,e), NNM, NNM);

    tmp_BflagFEM = BflagFEM(tmp_NOD);
    if sum(tmp_BflagFEM) == NPE1D
        H = norm(diff(ELXY(tmp_BflagFEM, :, e)), 'fro');
        ELB = elbtri(NPE1D, linspace(0, H, NPE1D));
        [idx, idy] = meshgrid(tmp_NOD(tmp_BflagFEM));
        GLK = GLK + sparse(idy, idx, -ALPHA * ELB, NNM, NNM);
    end
end

PHI = GLK \ GLF;

if percent_noise > 0
    n_c = (randn(size(PHI)) + 1i * randn(size(PHI))) / sqrt(2);
    PHI = PHI + percent_noise * PHI / 100.0 .* n_c;
end
if isfinite(additive_noise)
    PHI = awgn(PHI, additive_noise, 'measured');
end

% Interpolate onto inverse mesh to avoid inverse crime
thetaDetector = linspace(0, 2*pi - 2*pi/n_detector, n_detector)';
MX = a_axis * cos(thetaDetector);
MY = b_axis * sin(thetaDetector);
tri = delaunayTriangulation(GLXY_inverse(:,1), GLXY_inverse(:,2));
Mind_inv = nearestNeighbor(tri, MX, MY);

PHI2 = zeros(size(GLXY_inverse, 1), n_source);
for s = 1:n_source
    F = scatteredInterpolant(GLXY, PHI(:,s));
    F.Method = 'nearest';
    PHI2(:,s) = F(GLXY_inverse(:,1), GLXY_inverse(:,2));
end
PHI_obtained = PHI2(Mind_inv, :);
end
