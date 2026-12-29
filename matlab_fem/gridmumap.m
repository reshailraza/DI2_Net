function [grid, inc_areas] = gridmumap(X, Y, C, r, roc, theta)
x = roc.*cosd(theta);
y = roc.*sind(theta);
grid = cell(size(C));
inc_areas = r*0;
for ii = 1:numel(C)
    grid{ii} = X*0 + 1;
end
bIp = logical(X*0);
for ii = numel(x):-1:1
    bI = (X-x(ii)).^2+(Y-y(ii)).^2 <= r(ii).^2&~bIp;
    if C{1}(ii) > 1
        inc_areas(ii) = sum(sum(bI));
    end
%     bI = (X-x(ii)).^2+(Y-y(ii)).^2 <= r(ii).^2;
    bIp = bIp|bI;
    for jj = 1:numel(C)
        grid{jj}(bI) = C{jj}(ii);
    end
end
inc_areas = sort(inc_areas,'descend');
end