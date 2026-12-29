function ELK = elktri(NPE, NIP, IPD, ELXY, ELD, ELMUA, OMEGA, C)
%ELKTRI
%   ELKTRI called in MAIN to compute element matrices based on linear and
%   quadratic triangular elements and isoparametric formulation.
persistent AL1 AL2 AL3 ALWT const_IPD const_NIP
% Call function QUADRTRI to compute arrays of integration points and
% weights for the given NIP and IPD.
if isempty(AL1)
    const_IPD = 5; const_NIP = 7;
    [AL1, AL2, AL3, ALWT] = quadrtri(const_NIP, const_IPD);
end

if IPD ~= const_IPD || NIP ~= const_NIP
    error('Wrong IPD or NIP');
end

% Initialize the arrays.
m = size(ELXY,3);
ELK = zeros(NPE, NPE, m);

[SF, GDSF1, GDSF2, DET] = shapetri(NPE, AL1, AL2, AL3, ELXY);
CNST = 0.5 .* DET .* repmat(ALWT,[1 m]);
D = ELD.' * SF;
MUA = ELMUA.' * SF;
GDSF1 = permute(GDSF1,[3,1,2]);
GDSF2 = permute(GDSF2,[3,1,2]);

for ii = 1:m
    for NI = 1:NIP
        SF_ = SF(:,NI);
        CNST_ = CNST(NI,ii);
        GDSF1_ = GDSF1(ii,:,NI);
        GDSF2_ = GDSF2(ii,:,NI);
        S00 = SF_ * SF_.' * CNST_;
        S11 = GDSF1_.' * GDSF1_ * CNST_;
        S22 = GDSF2_.' * GDSF2_ * CNST_;
        ELK(:, :, ii) = ELK(:, :, ii) + ( -D(ii,NI)*(S11+S22) - (MUA(ii,NI)-1i*OMEGA/C)*S00 );
    end
end

% % For-loop on the numerical integration.
% for NI = 1:NIP
%     AC1 = AL1(NI);
%     AC2 = AL2(NI);
%     AC3 = AL3(NI);
%     [SF, GDSF, DET] = shapetri(NPE, AC1, AC2, AC3, ELXY);
%     CNST = 0.5 * DET * ALWT(NI);
%     
%     % X = ELXY(:,1).' * SF;
%     % Y = ELXY(:,2).' * SF;
%     D = ELD.' * SF;
%     MUA = ELMUA.' * SF;    
%     
%     S00 = SF * SF.' * CNST;
%     S11 = GDSF(1,:).' * GDSF(1,:) * CNST;
%     S22 = GDSF(2,:).' * GDSF(2,:) * CNST;
%     % S12 = GDSF(1,:).' * GDSF(2,:) * CNST;
%     % S21 = GDSF(2,:).' * GDSF(1,:) * CNST;
%     
%     ELK = ELK + ( -D*(S11+S22) - (MUA-1i*OMEGA/C)*S00 );
% end
end    

