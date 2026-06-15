from app.auth.security import (
    hash_password,
    verify_password,
    should_rehash_password,
    create_access_token,
    decode_access_token,
)

password = "Test123456!"

password_hash = hash_password(password)

print("password_hash:")
print(password_hash)

print("verify correct:", verify_password(password, password_hash))
print("verify wrong:", verify_password("wrong-password", password_hash))
print("should_rehash:", should_rehash_password(password_hash))

token = create_access_token(
    subject="user_123",
    role="developer",
    extra_claims={
        "email": "test@example.com",
    },
)

print("token:")
print(token)

payload = decode_access_token(token)

print("payload:")
print(payload)