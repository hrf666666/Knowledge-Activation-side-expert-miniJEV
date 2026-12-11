# 数控机床维护(专家库 v2026.11)

## 报警代码处置

FANUC 系统报警分三类:系统报警(900 系列需断电重启并记录,两次以上报电气控制组)、伺服报警(400 系列过热/过载,先停机 30 分钟散热,复归后空载试运行 10 分钟)、编程报警(PS 系列多为程序或参数错误,由刀具工艺组核对程序)。任何报警处置前必须将模式开关置于 MDI 并记录报警号与时间。

## 主轴故障

主轴异响伴温升超过 55 度时立即降速 50% 观察并检查润滑站油位;主轴热变形导致加工精度漂移超过 0.02 毫米的,安排夜间停机做 4 小时热补偿标定。主轴轴承寿命 8000 小时,到期强制更换,由机械传动组执行,更换后需 2 小时跑合。

## 换刀机构

刀库换刀超时报警(TOOL NOT CLAMP)多为刀臂到位开关积屑,现场清理并手动完成换刀循环 3 次;连续出现 3 次以上或刀臂错位的停机报修,严禁强制复位,错位校正由机械传动组带工装处理,约 2 小时。

## 导轨与丝杆

导轨润滑每 8 小时自动打油一次,油压低于 0.15 兆帕时润滑报警并锁定快移。丝杆反向间隙超过 0.015 毫米时由刀具工艺组做螺距补偿;丝杆异响伴振纹的停机检查联轴器与轴承,处置周期半天。

# CNC Machine Maintenance (English summary)

FANUC alarms: 900-series need power-cycle and escalation after two occurrences; 400-series servo alarms cool 30 minutes then 10-minute no-load test; PS-series go to process. Spindle noise with temperature above 55C means halve speed and check lube; bearing life 8000 hours forces replacement with 2-hour run-in. Tool-changer faults get 3 manual cycles after cleaning; misalignment needs the mechanical crew with fixtures. Guide-rail lube cycles every 8 hours at 0.15 MPa minimum; ball-screw backlash beyond 0.015 mm gets pitch compensation.
