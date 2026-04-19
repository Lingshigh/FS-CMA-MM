/**
 * FS-CMA-MM 认证工具模块
 * 处理用户注册、登录、Token管理等
 */

const API_BASE_KEY = 'fscmamm_api_base';
const ACCESS_TOKEN_KEY = 'fscmamm_access_token';
const REFRESH_TOKEN_KEY = 'fscmamm_refresh_token';
const USERNAME_KEY = 'fscmamm_username';
const USER_ID_KEY = 'fscmamm_user_id';
const TOKEN_EXPIRY_KEY = 'fscmamm_token_expiry';

// 获取API Base URL
function getApiBase() {
    return localStorage.getItem(API_BASE_KEY) || 'http://127.0.0.1:8000/api';
}

// 设置API Base URL
function setApiBase(base) {
    localStorage.setItem(API_BASE_KEY, base);
}

// 获取Access Token
function getAccessToken() {
    return localStorage.getItem(ACCESS_TOKEN_KEY) || '';
}

// 获取Token过期时间
function getTokenExpiry() {
    return localStorage.getItem(TOKEN_EXPIRY_KEY) || '';
}

// 检查Token是否即将过期（5分钟内）
function isTokenExpiringSoon() {
    const expiry = getTokenExpiry();
    if (!expiry) return false;
    const expiryTime = new Date(expiry).getTime();
    const now = Date.now();
    return expiryTime - now < 5 * 60 * 1000;
}

// 设置认证会话
function setAuthSession(payload) {
    // 计算token过期时间
    const expiresIn = payload.expires_in || 1800; // 默认30分钟
    const expiryTime = new Date(Date.now() + expiresIn * 1000).toISOString();

    localStorage.setItem(ACCESS_TOKEN_KEY, payload.access_token || '');
    localStorage.setItem(REFRESH_TOKEN_KEY, payload.refresh_token || '');
    localStorage.setItem(USERNAME_KEY, payload.username || '');
    localStorage.setItem(USER_ID_KEY, String(payload.user_id || ''));
    localStorage.setItem(TOKEN_EXPIRY_KEY, expiryTime);
}

// 清除认证会话
function clearAuthSession() {
    localStorage.removeItem(ACCESS_TOKEN_KEY);
    localStorage.removeItem(REFRESH_TOKEN_KEY);
    localStorage.removeItem(USERNAME_KEY);
    localStorage.removeItem(USER_ID_KEY);
    localStorage.removeItem(TOKEN_EXPIRY_KEY);
}

// 检查是否已登录
function isLoggedIn() {
    const token = getAccessToken();
    if (!token) return false;

    // 检查token是否过期
    const expiry = getTokenExpiry();
    if (expiry && new Date(expiry) < new Date()) {
        // Token已过期，尝试刷新
        console.log('Token已过期，尝试刷新...');
        return false; // 让调用者处理刷新
    }

    return true;
}

// 获取认证头
function authHeaders(extra = {}) {
    const token = getAccessToken();
    return {
        ...extra,
        Authorization: `Bearer ${token}`,
    };
}

// 获取用户信息
function getUserInfo() {
    return {
        username: localStorage.getItem(USERNAME_KEY) || '',
        userId: localStorage.getItem(USER_ID_KEY) || '',
    };
}

// 要求登录（未登录则跳转）
function requireLogin(redirectTo = 'hate-detection.html') {
    if (!isLoggedIn()) {
        const next = encodeURIComponent(redirectTo);
        window.location.href = `login.html?next=${next}`;
        return false;
    }
    return true;
}

// 异步API请求
async function apiRequest(path, options = {}, withAuth = false) {
    const url = `${getApiBase()}${path}`;
    const headers = { ...(options.headers || {}) };

    if (withAuth) {
        Object.assign(headers, authHeaders());
    }

    // 如果是POST/PUT请求且没有指定Content-Type，默认application/json
    if ((options.method === 'POST' || options.method === 'PUT' || options.method === 'PATCH')
        && !headers['Content-Type'] && !headers['content-type']) {
        headers['Content-Type'] = 'application/json';
    }

    const resp = await fetch(url, { ...options, headers });

    // 处理401未授权（Token过期）
    if (resp.status === 401 && withAuth) {
        const refreshed = await refreshToken();
        if (refreshed) {
            // 重新发起请求
            headers['Authorization'] = `Bearer ${getAccessToken()}`;
            const retryResp = await fetch(url, { ...options, headers });
            if (!retryResp.ok) {
                const data = await retryResp.json().catch(() => ({}));
                throw new Error(data.detail || data.message || `请求失败: ${retryResp.status}`);
            }
            return retryResp.json();
        } else {
            // 刷新失败，清除会话并跳转登录
            clearAuthSession();
            window.location.href = 'login.html?next=' + encodeURIComponent(window.location.pathname);
            throw new Error('登录已过期，请重新登录');
        }
    }

    const contentType = resp.headers.get('content-type') || '';
    const data = contentType.includes('application/json') ? await resp.json() : await resp.text();

    if (!resp.ok) {
        throw new Error(typeof data === 'string' ? data : (data.detail || data.message || JSON.stringify(data)));
    }

    return data;
}

// 刷新Token
async function refreshToken() {
    const refreshToken = localStorage.getItem(REFRESH_TOKEN_KEY);
    if (!refreshToken) return false;

    try {
        const url = `${getApiBase()}/auth/refresh`;
        const resp = await fetch(url, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ refresh_token: refreshToken }),
        });

        if (!resp.ok) return false;

        const data = await resp.json();
        setAuthSession(data);
        return true;
    } catch (e) {
        console.error('刷新Token失败:', e);
        return false;
    }
}

// 显示提示消息（轻量级toast）
function showToast(message, type = 'info', duration = 3000) {
    // 移除已存在的toast
    const existing = document.querySelector('.toast-notification');
    if (existing) existing.remove();

    const toast = document.createElement('div');
    toast.className = `toast-notification toast-${type}`;
    toast.innerHTML = `
        <span><i class="fas ${getToastIcon(type)}"></i></span>
        <span>${message}</span>
        <button onclick="this.parentElement.remove()">&times;</button>
    `;

    // 添加样式
    const style = document.createElement('style');
    style.id = 'toast-styles';
    style.textContent = `
        .toast-notification {
            position: fixed;
            top: 20px;
            right: 20px;
            padding: 16px 24px;
            border-radius: 8px;
            display: flex;
            align-items: center;
            gap: 12px;
            font-family: 'Rajdhani', sans-serif;
            font-size: 1rem;
            z-index: 10000;
            animation: toastIn 0.3s ease;
            box-shadow: 0 10px 40px rgba(0,0,0,0.5), 0 0 20px rgba(0, 245, 212, 0.2);
            max-width: 400px;
            clip-path: polygon(8px 0, 100% 0, 100% calc(100% - 8px), calc(100% - 8px) 100%, 0 100%, 0 8px);
        }
        .toast-notification button {
            background: none;
            border: none;
            color: inherit;
            font-size: 1.5rem;
            cursor: pointer;
            opacity: 0.7;
            padding: 0;
            line-height: 1;
        }
        .toast-notification button:hover {
            opacity: 1;
        }
        .toast-notification i {
            font-size: 1.2rem;
        }
        .toast-info {
            background: linear-gradient(135deg, rgba(26, 26, 62, 0.95), rgba(15, 15, 26, 0.98));
            color: #00f5d4;
            border: 1px solid rgba(0, 245, 212, 0.3);
        }
        .toast-success {
            background: linear-gradient(135deg, rgba(0, 50, 30, 0.95), rgba(10, 30, 20, 0.98));
            color: #00f5d4;
            border: 1px solid rgba(0, 245, 212, 0.3);
        }
        .toast-error {
            background: linear-gradient(135deg, rgba(50, 15, 30, 0.95), rgba(30, 5, 15, 0.98));
            color: #f72585;
            border: 1px solid rgba(247, 37, 133, 0.3);
        }
        .toast-warning {
            background: linear-gradient(135deg, rgba(50, 40, 15, 0.95), rgba(30, 25, 5, 0.98));
            color: #fca311;
            border: 1px solid rgba(252, 163, 17, 0.3);
        }
        @keyframes toastIn {
            from { transform: translateX(100%); opacity: 0; }
            to { transform: translateX(0); opacity: 1; }
        }
    `;

    if (!document.getElementById('toast-styles')) {
        document.head.appendChild(style);
    }

    document.body.appendChild(toast);

    // 自动移除
    setTimeout(() => {
        if (toast.parentElement) {
            toast.style.animation = 'toastIn 0.3s ease reverse';
            setTimeout(() => toast.remove(), 300);
        }
    }, duration);
}

function getToastIcon(type) {
    switch(type) {
        case 'success': return 'fa-check-circle';
        case 'error': return 'fa-exclamation-circle';
        case 'warning': return 'fa-exclamation-triangle';
        default: return 'fa-info-circle';
    }
}

// 显示加载中
function showLoading(element) {
    if (!element) return;
    element.disabled = true;
    element.dataset.originalText = element.innerHTML;
    element.innerHTML = '<i class="fas fa-spinner fa-spin"></i> 处理中...';
}

function hideLoading(element) {
    if (!element) return;
    element.disabled = false;
    element.innerHTML = element.dataset.originalText || element.innerHTML;
}

// 导出模块
window.FSAuth = {
    getApiBase,
    setApiBase,
    getAccessToken,
    isLoggedIn,
    isTokenExpiringSoon,
    setAuthSession,
    clearAuthSession,
    getUserInfo,
    requireLogin,
    apiRequest,
    refreshToken,
    showToast,
    showLoading,
    hideLoading,
};
