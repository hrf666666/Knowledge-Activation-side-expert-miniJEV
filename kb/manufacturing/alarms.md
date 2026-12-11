# 设备报警分级与响应(专家库 v2026.11)

## 三级报警体系

一级报警(红):安全回路断开、急停按下、碰撞检测触发、主轴过载 150%。处置:产线立即停机,设备主管 5 分钟内到场,挂牌上锁后排查,恢复需主管确认。二级报警(黄):伺服过热、气压失压、润滑油位低、冷却液温度高。处置:自动降速 50% 运行,当班 30 分钟内处置,无法消除的停机报修。三级报警(蓝/提示):保养到期提醒、耗材寿命预警、非关键传感器漂移。处置:记录并纳入下次保养计划,不停机。

## 响应时限

一级报警全流程(发生到恢复或明确方案)不超过 2 小时;二级报警 4 小时内闭环;三级报警 48 小时内登记处理。超时未闭环的自动升级一级并推送车间主任。夜班一级报警直接唤醒驻厂电气控制组值班工程师,到位时限 15 分钟。

## 报警风暴处置

单台设备 5 分钟内报警超过 20 条的判定为报警风暴(多为传感器总线故障),系统自动抑制重复报警只保留首条,值班人员按总线故障预案处理:断电 1 分钟重上电,恢复不了报电气控制组换总线模块。

## 报警数据分析

报警记录自动汇入设备健康看板,周会复盘:同一报警码周复发 3 次以上的列为顽固故障,由机械传动组或电气控制组立项根治,根治前修订点检项提前发现。

# Alarm Grading and Response (English summary)

Level-1 (red): safety loops, e-stops, collision detection, 150% spindle overload - full stop, supervisor on site within 5 minutes, 2-hour closure. Level-2 (yellow): servo heat, air/lube/coolant issues - auto 50% speed reduction, 4-hour closure. Level-3 (blue): maintenance reminders, 48-hour logging. Night-shift level-1 wakes the on-call engineer with a 15-minute SLA. Over 20 alarms in 5 minutes counts as an alarm storm from bus failure: power-cycle once, else replace the bus module. Weekly reviews flag recurring codes (3+/week) as chronic failures for root-cause projects.
