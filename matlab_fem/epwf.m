function b = epwf(t)
% Edge-preserving weighting function.

t = abs(t);
numberOfElements = length(t);
b = zeros(numberOfElements,1);

% Generalized Lorentzian
% % For diffusion coefficient.
% r1 = 0.0025;
% m1 = 1;
% b(1:numberOfElements/2) = ( (r1*r1)^m1 ) ./ ( (r1^2 + t(1:numberOfElements/2).^2).^m1 );

% % For absorption coefficient.
% r2 = 0.0025;
% m2 = 1;
% b(numberOfElements/2+1:end) = ( (r2*r2)^m2 ) ./ ( (r2^2 + t(numberOfElements/2+1:end).^2).^m2 );

r1 = 0.025;
m1 = 10;
b = ( ( (r1*r1)^m1 ) ./ ( (r1^2 + t.^2).^m1 ) );


% % Variational approach for edge-preserving regularization using coupled
% % pde's- Bouman & Sauer (Generalized total variation)
% % alpha = 1.1;
% % b(1:numberOfElements/2) = (1E-3)*(alpha/2)*(t(1:numberOfElements/2).^(alpha-2));
% %
% % alpha = 1.1;
% % b(numberOfElements/2+1:end) = (1E-3)*(alpha/2)*(t(numberOfElements/2+1:end).^(alpha-2));

% alpha = 1.1;
% b = (1E-3)*(alpha/2)*(t.^(alpha-2));


% % Variational approach for edge-preserving regularization using coupled
% % pde's- Perona & Malik
% b(1:numberOfElements/2) = exp(-(t(1:numberOfElements/2).^2));
%
% b(numberOfElements/2+1:end) = exp(-(t(numberOfElements/2+1:end).^2));

% b = exp(-(t.^2));

