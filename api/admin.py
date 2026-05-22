"""
Admin API endpoints - Dashboard stats, user management, summary management.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

from bson import ObjectId
from pymongo import DESCENDING

from api import auth


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def get_dashboard_stats() -> dict[str, Any]:
    """Lấy thống kê tổng quan hệ thống cho admin dashboard."""
    db = auth.get_database()
    users_col = db["users"]
    history_col = db["summary_history"]
    
    # Đếm tổng số users
    total_users = users_col.count_documents({})
    
    # Đếm tổng số summaries
    total_summaries = history_col.count_documents({})
    
    # Đếm summaries được tạo hôm nay (từ 00:00 UTC)
    today_start = _utc_now().replace(hour=0, minute=0, second=0, microsecond=0)
    today_summaries = history_col.count_documents({
        "createdAt": {"$gte": today_start}
    })
    
    # Đếm users đã login trong 24h qua
    last_24h = _utc_now() - timedelta(hours=24)
    active_users = users_col.count_documents({
        "lastLoginAt": {"$gte": last_24h}
    })
    
    # Thống kê summaries theo mode (type)
    pipeline = [
        {
            "$group": {
                "_id": "$request.type",
                "count": {"$sum": 1}
            }
        }
    ]
    mode_stats = list(history_col.aggregate(pipeline))
    
    model_usage = {
        "extractive": 0,
        "abstractive": 0,
        "hybrid": 0
    }
    for stat in mode_stats:
        mode = stat["_id"]
        if mode in model_usage:
            model_usage[mode] = stat["count"]
    
    return {
        "totalUsers": total_users,
        "totalSummaries": total_summaries,
        "todaySummaries": today_summaries,
        "activeUsers": active_users,
        "modelUsage": model_usage
    }


def get_summary_analytics(days: int = 30) -> dict[str, Any]:
    """Thống kê số lượng tóm tắt theo từng ngày."""
    db = auth.get_database()
    history_col = db["summary_history"]
    
    if days < 1:
        days = 1
        
    start_date = _utc_now() - timedelta(days=days - 1)
    start_date = start_date.replace(hour=0, minute=0, second=0, microsecond=0)
    
    cursor = history_col.find(
        {"createdAt": {"$gte": start_date}},
        {"createdAt": 1, "userId": 1}
    )
    
    data: dict[str, dict[str, Any]] = {}
    for i in range(days):
        d = (start_date + timedelta(days=i)).strftime("%Y-%m-%d")
        data[d] = {"sums": 0, "users": set()}
        
    for doc in cursor:
        dt = doc.get("createdAt")
        if not dt:
            continue
        ds = dt.strftime("%Y-%m-%d")
        if ds in data:
            data[ds]["sums"] += 1
            uid = doc.get("userId")
            if uid:
                data[ds]["users"].add(str(uid))
                
    result = []
    for i in range(days):
        d = (start_date + timedelta(days=i)).strftime("%Y-%m-%d")
        item = data[d]
        result.append({
            "date": d,
            "summaries": item["sums"],
            "users": len(item["users"])
        })
        
    return {"data": result}


def list_all_users(
    search: str | None = None,
    role: str = "all",
    status: str = "all",
    limit: int = 20,
    offset: int = 0,
) -> dict[str, Any]:
    """Lấy danh sách tất cả người dùng với filters và pagination."""
    db = auth.get_database()
    users_col = db["users"]
    history_col = db["summary_history"]
    
    # Build query filter
    query: dict[str, Any] = {}
    
    # Search filter
    if search and search.strip():
        search_term = search.strip()
        query["$or"] = [
            {"email": {"$regex": search_term, "$options": "i"}},
            {"fullName": {"$regex": search_term, "$options": "i"}}
        ]
    
    # Role filter
    if role != "all":
        query["role"] = role
    
    # Status filter
    if status == "active":
        query["isActive"] = True
    elif status == "banned":
        query["isActive"] = False
    
    # Get total count
    total = users_col.count_documents(query)
    
    # Get users with pagination
    users = list(users_col.find(query).sort("createdAt", DESCENDING).skip(offset).limit(limit))
    
    # Get summary count for each user
    result_users = []
    for user_doc in users:
        user_id = str(user_doc["_id"])
        summary_count = history_col.count_documents({"userId": user_id})
        
        last_login = user_doc.get("lastLoginAt")
        result_users.append({
            "id": user_id,
            "email": user_doc["email"],
            "fullName": user_doc.get("fullName", ""),
            "role": user_doc.get("role", "user"),
            "isActive": user_doc.get("isActive", True),
            "createdAt": user_doc.get("createdAt", _utc_now()).isoformat(),
            "lastLoginAt": last_login.isoformat() if last_login else None,
            "summaryCount": summary_count
        })
    
    return {
        "users": result_users,
        "total": total,
        "limit": limit,
        "offset": offset
    }


def update_user_role(admin_user_id: str, target_user_id: str, new_role: str) -> dict[str, Any]:
    """Cập nhật role của user. Không cho phép admin tự thay đổi role của chính mình thành user."""
    if new_role not in ("user", "admin"):
        raise auth.AuthError("INVALID_BODY", "Role phải là 'user' hoặc 'admin'.", 400)
    
    # Kiểm tra không cho phép admin tự hạ cấp chính mình
    if admin_user_id == target_user_id and new_role == "user":
        raise auth.AuthError("FORBIDDEN", "Không thể thay đổi role của chính mình thành user.", 403)
    
    db = auth.get_database()
    users_col = db["users"]
    
    try:
        target_oid = ObjectId(target_user_id)
    except Exception as e:
        raise auth.AuthError("INVALID_BODY", "User ID không hợp lệ.", 400) from e
    
    result = users_col.update_one(
        {"_id": target_oid},
        {"$set": {"role": new_role, "updatedAt": _utc_now()}}
    )
    
    if result.matched_count == 0:
        raise auth.AuthError("NOT_FOUND", "Không tìm thấy user.", 404)
    
    return {
        "id": target_user_id,
        "role": new_role
    }


def update_user_status(admin_user_id: str, target_user_id: str, is_active: bool) -> dict[str, Any]:
    """Khóa/mở khóa tài khoản. Không cho phép admin khóa chính mình."""
    # Kiểm tra không cho phép admin khóa chính mình
    if admin_user_id == target_user_id and not is_active:
        raise auth.AuthError("FORBIDDEN", "Không thể khóa tài khoản của chính mình.", 403)
    
    db = auth.get_database()
    users_col = db["users"]
    
    try:
        target_oid = ObjectId(target_user_id)
    except Exception as e:
        raise auth.AuthError("INVALID_BODY", "User ID không hợp lệ.", 400) from e
    
    result = users_col.update_one(
        {"_id": target_oid},
        {"$set": {"isActive": is_active, "updatedAt": _utc_now()}}
    )
    
    if result.matched_count == 0:
        raise auth.AuthError("NOT_FOUND", "Không tìm thấy user.", 404)
    
    return {
        "id": target_user_id,
        "isActive": is_active
    }


def delete_user(admin_user_id: str, target_user_id: str) -> dict[str, Any]:
    """Xóa user (soft delete). Không cho phép admin xóa chính mình."""
    # Kiểm tra không cho phép admin xóa chính mình
    if admin_user_id == target_user_id:
        raise auth.AuthError("FORBIDDEN", "Không thể xóa tài khoản của chính mình.", 403)
    
    db = auth.get_database()
    users_col = db["users"]
    history_col = db["summary_history"]
    
    try:
        target_oid = ObjectId(target_user_id)
    except Exception as e:
        raise auth.AuthError("INVALID_BODY", "User ID không hợp lệ.", 400) from e
    
    # Soft delete: set deletedAt
    now = _utc_now()
    result = users_col.update_one(
        {"_id": target_oid},
        {"$set": {"deletedAt": now, "isActive": False, "updatedAt": now}}
    )
    
    if result.matched_count == 0:
        raise auth.AuthError("NOT_FOUND", "Không tìm thấy user.", 404)
    
    # Soft delete summaries của user này
    history_col.update_many(
        {"userId": target_user_id},
        {"$set": {"deletedAt": now}}
    )
    
    return {
        "success": True,
        "message": "User deleted successfully"
    }


def list_all_summaries(
    search: str | None = None,
    mode: str = "all",
    user_id: str | None = None,
    from_date: str | None = None,
    to_date: str | None = None,
    limit: int = 20,
    offset: int = 0,
) -> dict[str, Any]:
    """Lấy tất cả lịch sử tóm tắt của mọi user với filters."""
    db = auth.get_database()
    history_col = db["summary_history"]
    users_col = db["users"]
    
    # Build query filter
    query: dict[str, Any] = {}
    
    # Exclude deleted summaries
    query["deletedAt"] = {"$exists": False}
    
    # Search filter
    if search and search.strip():
        search_term = search.strip()
        query["$or"] = [
            {"request.text": {"$regex": search_term, "$options": "i"}},
            {"result.summary": {"$regex": search_term, "$options": "i"}},
        ]
    
    # Mode filter
    if mode != "all":
        query["request.type"] = mode
    
    # User ID filter
    if user_id and user_id.strip():
        query["userId"] = user_id.strip()
    
    # Date range filter
    if from_date or to_date:
        date_filter: dict[str, Any] = {}
        if from_date:
            try:
                from_dt = datetime.fromisoformat(from_date.replace("Z", "+00:00"))
                date_filter["$gte"] = from_dt
            except Exception:
                pass
        if to_date:
            try:
                to_dt = datetime.fromisoformat(to_date.replace("Z", "+00:00"))
                date_filter["$lte"] = to_dt
            except Exception:
                pass
        if date_filter:
            query["createdAt"] = date_filter
    
    # Get total count
    total = history_col.count_documents(query)
    
    # Get stats
    stats_pipeline = [
        {"$match": {"deletedAt": {"$exists": False}}},
        {
            "$group": {
                "_id": "$request.type",
                "count": {"$sum": 1}
            }
        }
    ]
    mode_stats = list(history_col.aggregate(stats_pipeline))
    stats = {
        "extractive": 0,
        "abstractive": 0,
        "hybrid": 0
    }
    for stat in mode_stats:
        mode_type = stat["_id"]
        if mode_type in stats:
            stats[mode_type] = stat["count"]
    
    # Get summaries with pagination
    summaries_docs = list(history_col.find(query).sort("createdAt", DESCENDING).skip(offset).limit(limit))
    
    # Build user map
    user_ids = list(set(doc.get("userId") for doc in summaries_docs if doc.get("userId")))
    user_map = {}
    if user_ids:
        for user_id_str in user_ids:
            try:
                user_oid = ObjectId(user_id_str)
                user_doc = users_col.find_one({"_id": user_oid})
                if user_doc:
                    user_map[user_id_str] = {
                        "email": user_doc.get("email", ""),
                        "fullName": user_doc.get("fullName", "")
                    }
            except Exception:
                pass
    
    # Build result
    result_summaries = []
    for doc in summaries_docs:
        user_id_str = doc.get("userId", "")
        user_info = user_map.get(user_id_str, {"email": "", "fullName": ""})
        
        request_data = doc.get("request", {})
        result_data = doc.get("result", {})
        
        summary_text = result_data.get("summary", "")
        word_count = len(summary_text.split()) if summary_text else 0
        
        result_summaries.append({
            "id": str(doc["_id"]),
            "userId": user_id_str,
            "userName": user_info["fullName"],
            "userEmail": user_info["email"],
            "mode": request_data.get("type", ""),
            "source": request_data.get("text", "")[:500],
            "summary": summary_text[:500],
            "wordCount": word_count,
            "createdAt": doc.get("createdAt", _utc_now()).isoformat()
        })
    
    return {
        "summaries": result_summaries,
        "total": total,
        "stats": stats
    }


def get_summary_detail(summary_id: str) -> dict[str, Any]:
    """Lấy chi tiết một bản tóm tắt."""
    db = auth.get_database()
    history_col = db["summary_history"]
    users_col = db["users"]
    
    try:
        summary_oid = ObjectId(summary_id)
    except Exception as e:
        raise auth.AuthError("INVALID_BODY", "Summary ID không hợp lệ.", 400) from e
    
    doc = history_col.find_one({"_id": summary_oid, "deletedAt": {"$exists": False}})
    if not doc:
        raise auth.AuthError("NOT_FOUND", "Không tìm thấy summary.", 404)
    
    # Get user info
    user_id_str = doc.get("userId", "")
    user_info = {"id": user_id_str, "email": "", "fullName": ""}
    if user_id_str:
        try:
            user_oid = ObjectId(user_id_str)
            user_doc = users_col.find_one({"_id": user_oid})
            if user_doc:
                user_info = {
                    "id": user_id_str,
                    "email": user_doc.get("email", ""),
                    "fullName": user_doc.get("fullName", "")
                }
        except Exception:
            pass
    
    request_data = doc.get("request", {})
    result_data = doc.get("result", {})
    meta_data = result_data.get("meta", {})
    sentiment_data = result_data.get("sentiment")
    
    summary_text = result_data.get("summary", "")
    word_count = len(summary_text.split()) if summary_text else 0
    
    response = {
        "id": summary_id,
        "userId": user_id_str,
        "user": user_info,
        "mode": request_data.get("type", ""),
        "length": request_data.get("length", "medium"),
        "lang": request_data.get("language", "vi"),
        "source": request_data.get("text", ""),
        "summary": summary_text,
        "sentiment": sentiment_data,
        "extractiveModelId": meta_data.get("model", "") if meta_data.get("type") == "extractive" else None,
        "abstractiveModelId": meta_data.get("model", "") if meta_data.get("type") == "abstractive" else None,
        "wordCount": word_count,
        "createdAt": doc.get("createdAt", _utc_now()).isoformat()
    }
    
    return response


def delete_summary(summary_id: str) -> dict[str, Any]:
    """Xóa một bản tóm tắt (soft delete)."""
    db = auth.get_database()
    history_col = db["summary_history"]
    
    try:
        summary_oid = ObjectId(summary_id)
    except Exception as e:
        raise auth.AuthError("INVALID_BODY", "Summary ID không hợp lệ.", 400) from e
    
    now = _utc_now()
    result = history_col.update_one(
        {"_id": summary_oid, "deletedAt": {"$exists": False}},
        {"$set": {"deletedAt": now}}
    )
    
    if result.matched_count == 0:
        raise auth.AuthError("NOT_FOUND", "Không tìm thấy summary.", 404)
    
    return {
        "success": True,
        "message": "Summary deleted successfully"
    }


def delete_summaries_bulk(summary_ids: list[str]) -> dict[str, Any]:
    """Xóa nhiều bản tóm tắt cùng lúc (soft delete)."""
    if not summary_ids:
        raise auth.AuthError("INVALID_BODY", "Danh sách summaryIds không được rỗng.", 400)
    
    db = auth.get_database()
    history_col = db["summary_history"]
    
    # Convert to ObjectId
    oids = []
    for sid in summary_ids:
        try:
            oids.append(ObjectId(sid))
        except Exception:
            pass
    
    if not oids:
        raise auth.AuthError("INVALID_BODY", "Không có summary ID hợp lệ.", 400)
    
    now = _utc_now()
    result = history_col.update_many(
        {"_id": {"$in": oids}, "deletedAt": {"$exists": False}},
        {"$set": {"deletedAt": now}}
    )
    
    deleted_count = result.modified_count
    
    return {
        "success": True,
        "deleted": deleted_count,
        "message": f"{deleted_count} summaries deleted successfully"
    }


def get_recent_activities(limit: int = 10, offset: int = 0) -> dict[str, Any]:
    """
    Lấy danh sách hoạt động gần đây.
    Query từ users (registered, login) và summary_history (summary_created).
    """
    db = auth.get_database()
    users_col = db["users"]
    history_col = db["summary_history"]
    
    activities = []
    
    # 1. User registered events (từ users.createdAt)
    recent_users = list(
        users_col.find(
            {"deletedAt": {"$exists": False}},
            {"_id": 1, "email": 1, "fullName": 1, "createdAt": 1}
        )
        .sort("createdAt", DESCENDING)
        .limit(limit * 2)  # Lấy nhiều hơn để merge
    )
    
    for user in recent_users:
        created_at = user.get("createdAt")
        if not created_at:
            continue  # Skip users without createdAt
        activities.append({
            "id": f"reg_{user['_id']}",
            "type": "user_registered",
            "userId": str(user["_id"]),
            "userName": user.get("fullName", ""),
            "userEmail": user.get("email", ""),
            "metadata": {},
            "createdAt": created_at,
            "_sort_time": created_at
        })
    
    # 2. User login events (từ users.lastLoginAt)
    recent_logins = list(
        users_col.find(
            {"lastLoginAt": {"$exists": True}, "deletedAt": {"$exists": False}},
            {"_id": 1, "email": 1, "fullName": 1, "lastLoginAt": 1}
        )
        .sort("lastLoginAt", DESCENDING)
        .limit(limit * 2)
    )
    
    for user in recent_logins:
        last_login = user.get("lastLoginAt")
        if last_login:
            activities.append({
                "id": f"login_{user['_id']}_{int(last_login.timestamp())}",
                "type": "user_login",
                "userId": str(user["_id"]),
                "userName": user.get("fullName", ""),
                "userEmail": user.get("email", ""),
                "metadata": {},
                "createdAt": last_login,
                "_sort_time": last_login
            })
    
    # 3. Summary created events (từ summary_history)
    recent_summaries = list(
        history_col.find(
            {"deletedAt": {"$exists": False}},
            {"_id": 1, "userId": 1, "request": 1, "createdAt": 1}
        )
        .sort("createdAt", DESCENDING)
        .limit(limit * 2)
    )
    
    # Build user map cho summaries
    summary_user_ids = list(set(doc.get("userId") for doc in recent_summaries if doc.get("userId")))
    user_map = {}
    if summary_user_ids:
        for uid in summary_user_ids:
            try:
                user_oid = ObjectId(uid)
                user_doc = users_col.find_one({"_id": user_oid})
                if user_doc:
                    user_map[uid] = {
                        "email": user_doc.get("email", ""),
                        "fullName": user_doc.get("fullName", "")
                    }
            except Exception:
                pass
    
    for summary in recent_summaries:
        created_at = summary.get("createdAt")
        if not created_at:
            continue  # Skip summaries without createdAt
        
        user_id = summary.get("userId", "")
        user_info = user_map.get(user_id, {"email": "", "fullName": ""})
        request_data = summary.get("request", {})
        
        activities.append({
            "id": f"sum_{summary['_id']}",
            "type": "summary_created",
            "userId": user_id,
            "userName": user_info["fullName"],
            "userEmail": user_info["email"],
            "metadata": {
                "mode": request_data.get("type", ""),
                "length": request_data.get("length", "medium")
            },
            "createdAt": created_at,
            "_sort_time": created_at
        })
    
    # Filter out activities without valid _sort_time
    valid_activities = [act for act in activities if act.get("_sort_time")]
    
    # Sort tất cả activities theo time DESC
    valid_activities.sort(key=lambda x: x["_sort_time"], reverse=True)
    
    # Pagination
    total = len(valid_activities)
    paginated = valid_activities[offset:offset + limit]
    
    # Remove _sort_time và convert datetime sang ISO string
    result_activities = []
    for act in paginated:
        act.pop("_sort_time", None)
        created_at = act["createdAt"]
        if isinstance(created_at, datetime):
            act["createdAt"] = created_at.isoformat()
        else:
            act["createdAt"] = str(created_at) if created_at else ""
        result_activities.append(act)
    
    return {
        "activities": result_activities,
        "total": total
    }
