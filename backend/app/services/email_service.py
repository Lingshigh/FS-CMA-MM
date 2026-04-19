"""
邮件服务 - 使用 FastAPI-Mail
"""
from fastapi_mail import FastMail, MessageSchema, ConnectionConfig, MessageType
from pydantic import EmailStr
from app.config import settings


def _build_config() -> ConnectionConfig:
    return ConnectionConfig(
        MAIL_USERNAME=settings.MAIL_USERNAME,
        MAIL_PASSWORD=settings.MAIL_PASSWORD,
        MAIL_FROM=settings.MAIL_FROM,
        MAIL_FROM_NAME=settings.MAIL_FROM_NAME,
        MAIL_PORT=settings.MAIL_PORT,
        MAIL_SERVER=settings.MAIL_SERVER,
        MAIL_STARTTLS=settings.MAIL_STARTTLS,
        MAIL_SSL_TLS=settings.MAIL_SSL_TLS,
        USE_CREDENTIALS=settings.USE_CREDENTIALS,
        VALIDATE_CERTS=True,
    )


_fm: FastMail | None = None


def get_fastmail() -> FastMail:
    global _fm
    if _fm is None:
        _fm = FastMail(_build_config())
    return _fm


# HTML 邮件模板

def _base_html(title: str, content: str) -> str:
    return f"""
<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8">
  <style>
    body {{ font-family: 'Segoe UI', sans-serif; background: #0a0f1e; color: #c8d6e5; margin: 0; padding: 0; }}
    .container {{ max-width: 520px; margin: 40px auto; background: #0d1b2a;
                  border: 1px solid #00d4ff33; border-radius: 12px; overflow: hidden; }}
    .header {{ background: linear-gradient(135deg, #0d1b2a, #1a2744); padding: 32px;
               text-align: center; border-bottom: 1px solid #00d4ff33; }}
    .header h1 {{ color: #00d4ff; font-size: 22px; margin: 0; letter-spacing: 2px; text-transform: uppercase; }}
    .body {{ padding: 32px; }}
    .code {{ font-size: 40px; font-weight: 700; letter-spacing: 12px; color: #00d4ff;
             text-align: center; background: #00d4ff11; border: 1px solid #00d4ff44;
             border-radius: 8px; padding: 20px; margin: 24px 0; }}
    .note {{ color: #8899aa; font-size: 13px; text-align: center; margin-top: 16px; }}
    .footer {{ padding: 20px 32px; text-align: center; color: #445566; font-size: 12px;
               border-top: 1px solid #00d4ff22; }}
  </style>
</head>
<body>
  <div class="container">
    <div class="header"><h1>FS-CMA-MM 检测系统</h1></div>
    <div class="body">
      <h2 style="color:#e0f0ff;margin-top:0">{title}</h2>
      {content}
    </div>
    <div class="footer">© 2024 FS-CMA-MM | 请勿回复此邮件</div>
  </div>
</body>
</html>"""


async def send_verification_email(email: EmailStr, username: str, code: str) -> None:
    """发送 6 位验证码邮件。"""
    content = f"""
    <p>您好，<strong style="color:#00d4ff">{username}</strong>：</p>
    <p>请使用以下验证码完成邮箱验证：</p>
    <div class="code">{code}</div>
    <p class="note">验证码有效期 <strong>30 分钟</strong>，请勿泄露给他人。</p>
    """
    message = MessageSchema(
        subject="【FS-CMA-MM】邮箱验证码",
        recipients=[email],
        body=_base_html("邮箱验证", content),
        subtype=MessageType.html,
    )
    await get_fastmail().send_message(message)


async def send_password_reset_email(email: EmailStr, username: str, reset_link: str) -> None:
    """发送密码重置邮件。"""
    content = f"""
    <p>您好，<strong style="color:#00d4ff">{username}</strong>：</p>
    <p>我们收到了您的密码重置请求，点击下方按钮重置密码：</p>
    <div style="text-align:center;margin:28px 0">
      <a href="{reset_link}" style="display:inline-block;padding:14px 32px;
         background:#00d4ff;color:#0a0f1e;text-decoration:none;
         border-radius:6px;font-weight:700;font-size:15px">重置密码</a>
    </div>
    <p class="note">链接有效期 <strong>30 分钟</strong>。若非本人操作请忽略。</p>
    """
    message = MessageSchema(
        subject="【FS-CMA-MM】密码重置",
        recipients=[email],
        body=_base_html("密码重置", content),
        subtype=MessageType.html,
    )
    await get_fastmail().send_message(message)
