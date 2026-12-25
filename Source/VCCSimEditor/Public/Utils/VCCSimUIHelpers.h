/*
* Copyright (C) 2025 Visual Computing Research Center, Shenzhen University
*
* This program is free software: you can redistribute it and/or modify
* it under the terms of the GNU Affero General Public License as published
* by the Free Software Foundation, either version 3 of the License, or
* (at your option) any later version.
*
* This program is distributed in the hope that it will be useful,
* but WITHOUT ANY WARRANTY; without even the implied warranty of
* MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
* GNU Affero General Public License for more details.
*
* You should have received a copy of the GNU Affero General Public License
* along with this program. If not, see <https://www.gnu.org/licenses/>.
*/

#pragma once

#include "CoreMinimal.h"
#include "Widgets/SWidget.h"
#include "Widgets/Input/SNumericEntryBox.h"
#include "Styling/SlateTypes.h"

/**
 * Unified Slate design system and widget factory for all VCCSim Editor panels.
 * Provides consistent dark obsidian surfaces, rounded cards, pill toggle chips,
 * adaptive micro-fields, and button styles that stay crisp at any sidebar width.
 */
class VCCSIMEDITOR_API FVCCSimUIHelpers
{
public:
    // ============================================================================
    // DESIGN TOKENS — COLORS & TYPOGRAPHY
    // ============================================================================

    static FLinearColor ColorCanvas();
    static FLinearColor ColorHeader();
    static FLinearColor ColorCard();
    static FLinearColor ColorWell();
    static FLinearColor ColorBorder();
    static FLinearColor ColorDivider();

    static FLinearColor ColorAccent();
    static FLinearColor ColorSuccess();
    static FLinearColor ColorDanger();
    static FLinearColor ColorAmber();

    static FLinearColor ColorTextPrimary();
    static FLinearColor ColorTextSecondary();
    static FLinearColor ColorTextMuted();

    static FSlateFontInfo FontTitle();
    static FSlateFontInfo FontCardTitle();
    static FSlateFontInfo FontSubHeader();
    static FSlateFontInfo FontLabel();
    static FSlateFontInfo FontMicroLabel();
    static FSlateFontInfo FontButton();
    static FSlateFontInfo FontMono();

    // ============================================================================
    // DESIGN TOKENS — BRUSHES & BUTTON STYLES
    // ============================================================================

    static const FSlateBrush* GetCanvasBrush();
    static const FSlateBrush* GetHeaderBrush();
    static const FSlateBrush* GetCardBrush();
    static const FSlateBrush* GetWellBrush();
    static const FSlateBrush* GetDividerBrush();
    static const FSlateBrush* GetSegmentedTrackBrush();

    static const FSlateBrush* GetPillNeutralBrush();
    static const FSlateBrush* GetPillAccentBrush();
    static const FSlateBrush* GetPillSuccessBrush();
    static const FSlateBrush* GetPillAmberBrush();
    static const FSlateBrush* GetPillDisabledBrush();

    static const FButtonStyle& GetSecondaryButtonStyle();
    static const FButtonStyle& GetPrimaryButtonStyle();
    static const FButtonStyle& GetSuccessButtonStyle();
    static const FButtonStyle& GetDangerButtonStyle();
    static const FButtonStyle& GetGhostButtonStyle();
    static const FButtonStyle& GetChipButtonStyle();
    static const FButtonStyle& GetTabActiveButtonStyle();
    static const FButtonStyle& GetTabInactiveButtonStyle();

    // ============================================================================
    // LAYOUT & CONTAINER PRIMITIVES
    // ============================================================================

    static TSharedRef<SWidget> CreateSeparator();
    static TSharedRef<SWidget> CreateSectionHeader(const FString& Title);
    static TSharedRef<SWidget> CreateWell(TSharedRef<SWidget> Content, const FMargin& Padding = FMargin(6.f, 4.f));

    /** Non-collapsible rounded card with crisp title header and optional right-aligned badge/widget. */
    static TSharedRef<SWidget> CreateCard(
        const FString& Title,
        TSharedRef<SWidget> Content,
        TSharedPtr<SWidget> HeaderRight = nullptr);

    /** Collapsible rounded card with smooth header toggle and optional right-aligned badge/widget. */
    static TSharedRef<SWidget> CreateCollapsibleCard(
        const FString& Title,
        TSharedRef<SWidget> Content,
        bool& bExpanded,
        TSharedPtr<SWidget> HeaderRight = nullptr);

    /** Compact rounded pill badge (for status indicators, counts, and readouts). */
    static TSharedRef<SWidget> CreateStatusBadge(
        TFunction<FText()> TextFn,
        TFunction<FLinearColor()> AccentColorFn);

    /** Compact inline horizontal property row (AutoWidth label + FillWidth content). */
    static TSharedRef<SWidget> CreatePropertyRow(
        const FString& Label,
        TSharedRef<SWidget> Content,
        float MinLabelWidth = 0.f);

    /**
     * Vertical micro-field: subtle uppercase/muted label stacked above a full-width control.
     * Prevents horizontal clipping in 2- or 3-column grids even inside narrow docked sidebars.
     */
    static TSharedRef<SWidget> CreateLabeledField(
        const FString& Label,
        TSharedRef<SWidget> Content,
        const FString& ToolTip = FString(),
        TFunction<bool()> IsEnabledFn = nullptr);

    // ============================================================================
    // INPUT & ACTION WIDGETS
    // ============================================================================

    /** Vertical micro-field wrapping a float SNumericEntryBox inside a clean recessed well. */
    static TSharedRef<SWidget> CreateNumericFieldFloat(
        const FString& Label,
        TSharedPtr<SNumericEntryBox<float>>& SpinBox,
        TOptional<float>& Value,
        float& ActualVariable,
        float MinValue,
        float MaxValue,
        float DeltaValue,
        bool bAllowSpin = true,
        const FString& ToolTip = FString(),
        TFunction<void(float)> OnCommitOrChange = nullptr,
        TFunction<bool()> IsEnabledFn = nullptr);

    /** Vertical micro-field wrapping an int32 SNumericEntryBox inside a clean recessed well. */
    static TSharedRef<SWidget> CreateNumericFieldInt(
        const FString& Label,
        TSharedPtr<SNumericEntryBox<int32>>& SpinBox,
        TOptional<int32>& Value,
        int32& ActualVariable,
        int32 MinValue,
        int32 MaxValue,
        int32 DeltaValue,
        bool bAllowSpin = true,
        const FString& ToolTip = FString(),
        TFunction<void(int32)> OnCommitOrChange = nullptr,
        TFunction<bool()> IsEnabledFn = nullptr);

    /**
     * Modern interactive pill toggle chip (ideal inside SWrapBox).
     * Shows a crisp status dot + label with 3 states: active (accent/emerald), inactive (slate),
     * and unavailable/disabled (dimmed).
     */
    static TSharedRef<SWidget> CreateToggleChip(
        const FString& Label,
        const FString& ToolTip,
        TFunction<bool()> IsCheckedFn,
        TFunction<void()> OnToggleFn,
        TFunction<bool()> IsEnabledFn = nullptr,
        TFunction<bool()> IsAvailableFn = nullptr,
        bool bUseSuccessAccent = false);

    /** Centered, rounded action button with consistent padding and typography. */
    static TSharedRef<SWidget> CreateActionButton(
        const FString& Label,
        const FButtonStyle& Style,
        TFunction<FReply()> OnClicked,
        TFunction<bool()> IsEnabledFn = nullptr,
        const FString& ToolTip = FString(),
        const FMargin& Padding = FMargin(10.f, 5.f));

    /** Action button whose text and enabled state update dynamically. */
    static TSharedRef<SWidget> CreateDynamicButton(
        TFunction<FText()> TextFn,
        const FButtonStyle& Style,
        TFunction<FReply()> OnClicked,
        TFunction<bool()> IsEnabledFn = nullptr,
        const FString& ToolTip = FString(),
        const FMargin& Padding = FMargin(10.f, 5.f),
        TSharedPtr<SButton>* OutButton = nullptr);

    // ============================================================================
    // NOTIFICATIONS
    // ============================================================================

    static void ShowNotification(const FString& Message, bool bIsError = false);

private:
    FVCCSimUIHelpers() = delete;
};
